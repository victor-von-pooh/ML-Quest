# 部品の組で組み立てる学習のスクリプトに差す, 出力の部品と作り方の部品.
# 部品は, 学習のスクリプトに書き出すコードの文と, 名乗りの値の組として持つ.
# 部品どうしは互いを見ず, 骨 (assembly.py) の決まった口と入口だけで受け渡し
from string import Template
from typing import Any, Optional, cast

from ml_quest.data import FIELD_INPUT_LAYERS, MIN_ARRAY_SIZE
from ml_quest.frames import ASSEMBLY_PAIRS, FRAMES, TEXT_DECODINGS
from ml_quest.handoff import (
    ARRAY_MODEL_EXAMPLES, COMPLEX_MODEL_EXAMPLES, DECODING_EXAMPLES,
    DENOISE_SECONDS, MULTILINGUAL_WRITER, SEGMENT_SECONDS, writer_of
)
from ml_quest.names import METRIC_NAMES
from ml_quest.problem import active_value
from ml_quest.questions import BASED_METHODS, PART
from ml_quest.skeleton import (
    REGRESSION_METRICS, based_step, literal, method_label, outcome_threshold,
    positive_code, positive_text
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
# - reference_metrics(state): 判定の表の指標のある行とテスト用の評価に,
#   参考として足す指標 (metric, 画面の名前 name, 判定の表の説明に足す文
#   note) の並び. 判定と結論には使わない
# - plain_rows(caller, dataset, split, state, added): 判定の表の指標の無い
#   行 (作り方の部品が足した相手 added の行も)
# - save_tables(experiment, dataset, split, caller, state): 追加の評価の表
# - check_output(output, x, spec, cfg, state): 1 バッチの確認. 止める文と,
#   state に足す値 (1 刻みの秒など. train.log と bundle_options へ) の組.
#   spec と cfg は作り方の部品の check_method と同じ (正解の tokenizer と
#   定義のノードの比べなど). 足す値の note は state に入れず, train.log に
#   注意として書く
# - bundle_options(state): make_bundle に渡す出力の形などの引数
# 定めなくてよい口 (OPTIONAL_PORTS) は, 定めた部品が名乗り (ASSEMBLY_OUTPUTS)
# の ports に書く. 書かない部品には骨が既定を足す (assembly.py の
# DEFAULT_PORTS)
OUTPUT_PORTS = (
    "VERDICT_NOTE", "output_width", "target_state", "train_target",
    "forward", "predict", "batch_values", "decode", "join_predictions",
    "item_values", "metric_value", "rivals", "row_extras",
    "reference_metrics", "plain_rows", "save_tables", "check_output",
    "bundle_options",
)

# 出力の部品が定めなくてよい口 (骨が定めずに呼ぶが, 定めない部品には骨が
# 既定を足す)
# - count_target(dataset, split, state): 判定の表とテスト用の評価で数える
#   正解 (item_values と row_extras の target). 既定は分割の正解の tensor
#   (dataset.tensors の 2 つ目). 時間の区間は分割の表の区間の秒を数える
#   (学習の正解は刻みにした tensor で, 数える正解とは違うため)
# - bundle_decision(dataset, decision): 推論パッケージに渡す意思決定. 既定は
#   問題の設定のまま. クラスは, 陽性クラスを推論パッケージのクラスで
#   書き直す
# - column_names(dataset, count): 判定の表の列の名前. 既定はデータセットの
#   正解の列の名前. 数値の配列は正解の列が 1 つで, 判定はチャンネルごと
#   なので, チャンネルの名前を返す
# - log_test(experiment, numerators, denominators, state): テスト用の評価を
#   train.log に書く形. 既定は全ての列をまとめた 1 つの値. 数値の配列は,
#   単位の違うチャンネルを混ぜないように, チャンネルごとの値を書く
# - marked_rows(rows, dataset, split, state): 判定に使わない行に理由
#   (reason) を書いた表と, 表の説明に足す文. 既定は表のまま. 数値の配列は,
#   学習しない相手でも当てられるチャンネルの行に書く
OPTIONAL_PORTS = ("count_target", "bundle_decision", "column_names",
                  "log_test", "marked_rows")

# 作り方の部品が書き出すコードで定める決まった口
# - check_method(spec, path, cfg): 出力先を作る前の確認 (学習済みの重みを読む
#   ノードの有無, 名前とバージョンの比べ). 止める文か None
# - apply_method(model, spec, base_dir, cfg, experiment, dataset, state):
#   学習するパラメータの範囲と初期値の決め方. spec は実験にコピーした定義,
#   base_dir は定義の中の相対の参照 (外部の重みなど) の起点. 返すのは判定
#   の表に足す相手 (名前 name, 判定に使う分割の予測を控えた骨の
#   SavedCaller の caller, 比べる正解の列 column, 判定の表の trivial_kind
#   の値 kind) の並び. ModelCaller は分割ごとの予測を控えるので持ち越さない
METHOD_PORTS = ("check_method", "apply_method")

# 作り方の部品が呼んでよい出力の部品の口. 学習する所が出力の計算に使われるか
# を, 学習と同じ呼び方で確かめるため
METHOD_CALLS = ("train_target", "forward")

# 出力の部品: クラス. 出力はクラスごとの logits, 正解はクラスの番号
CLASS_CODE = '''

# 出力の部品: クラス (出力はクラスごとの logits. 正解はクラスの番号)

# 推論パッケージの出力の形 (ML-Inference の FORM_NAMES)
FORM = $form

# 陽性クラス (問題の設定の答え. データに書いてある値で, 答えていなければ
# None)
POSITIVE_CLASS = $positive

# 問題の損得から決めた, 陽性クラスの確率の境目 (ML-Quest の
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

    Raises
    ----------
    ValueError
        陽性クラスがどのクラスかを決められない場合
    """
    # 陽性クラスは, 推測で数えずに学習の前に止める
    reason = read_positive(dataset)[2]
    if reason is not None:
        raise ValueError(reason)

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


def reference_metrics(state: dict) -> list[dict]:
    """
    判定の表とテスト用の評価に参考として足す指標を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    found: list[dict]
        空 (クラスには参考の指標が無い)
    """
    found: list[dict] = []

    return found


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list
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
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        モデルと, 常に学習用の最頻値を返すモデルが当てた行の数の 1 行.
        続けて, 足した相手ごとに, その相手が当てた行の数の 1 行
        (trivial_answer は None)
    """
    # 当たりの数は accuracy の 1 件ごとの数の和
    hits, _ = count_items(caller, dataset, split, "accuracy", state)
    rival = ConstantCaller(one_hot(state["mode"], len(state["share"])))
    rival_hits, _ = count_items(rival, dataset, split, "accuracy", state)
    rows = [{
        "rows": int(hits.shape[0]), "correct": int(hits.sum()),
        "trivial_correct": int(rival_hits.sum()),
        "trivial_answer": class_label(state["mode"], state["classes"]),
        "trivial_kind": "constant",
    }]

    # 足した相手 (同じ件で数える)
    for item in added:
        rival_hits, _ = count_items(item["caller"], dataset, split,
                                    "accuracy", state)
        rows.append({
            "rows": int(hits.shape[0]), "correct": int(hits.sum()),
            "trivial_correct": int(rival_hits.sum()),
            "trivial_answer": None, "trivial_name": item["name"],
            "trivial_kind": item["kind"],
        })

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    2 クラスで陽性クラスが分かるとき, 正解と答えの組ごとの行の数を,
    見逃しと空振りの表 (evaluations/outcomes_<分割>.json. 1 行) に書く関数

    答えは, 問題の損得から決めた境目 (THRESHOLD) があれば陽性クラスの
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
    # 2 クラスで陽性クラスを答えていて, 行がある場合だけ書き出し
    _, y = dataset.tensors(split)
    number, name = positive_number(dataset), read_positive(dataset)[1]
    if number is None or y.shape[0] == 0:
        return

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


def reference_metrics(state: dict) -> list[dict]:
    """
    判定の表とテスト用の評価に参考として足す指標を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    found: list[dict]
        空 (値には参考の指標が無い)
    """
    found: list[dict] = []

    return found


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list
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
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        モデルの絶対誤差が相手より小さい行 (better_rows) と大きい行
        (worse_rows) の数. 1 列なら学習用の平均値, 中央値, 最頻値の相手
        ごとに 1 行, 複数の列なら列ごとの平均値の相手の 1 行. 続けて,
        足した相手ごとに 1 行 (絶対誤差は行ごとの列の平均.
        trivial_answer は None)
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
            "trivial_kind": "constant",
        })
        return [*rows, *added_rows(error, dataset, split, state, added)]
    for item in rivals(state):
        rival, _ = count_items(item["caller"], dataset, split, "mae", state)
        rows.append({
            "rows": int(error.shape[0]),
            "better_rows": int((error[:, 0] < rival[:, 0]).sum()),
            "worse_rows": int((error[:, 0] > rival[:, 0]).sum()),
            "trivial_answer": item["answer"], "trivial_name": item["name"],
            "trivial_kind": "constant",
        })

    return [*rows, *added_rows(error, dataset, split, state, added)]


def added_rows(
    error: Any, dataset: Dataset, split: str, state: dict, added: list
) -> list[dict]:
    """
    作り方の部品が足した相手ごとに, 判定の表の指標の無い行を作る関数

    Parameters
    ----------
    error: Any
        モデルの 1 件ごと, 列ごとの絶対誤差
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        判定に使う分割 (test か valid)
    state: dict
        target_state の値
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        相手ごとに, モデルの絶対誤差が相手より小さい行と大きい行の数の
        1 行 (行ごとの列の平均で比べる. trivial_answer は None)
    """
    rows = []
    model = error.mean(axis=1)
    for item in added:
        rival, _ = count_items(item["caller"], dataset, split, "mae", state)
        trivial = rival.mean(axis=1)
        rows.append({
            "rows": int(model.shape[0]),
            "better_rows": int((model < trivial).sum()),
            "worse_rows": int((model > trivial).sum()),
            "trivial_answer": None, "trivial_name": item["name"],
            "trivial_kind": item["kind"],
        })

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    正解の列ごとに, モデルの MAE と, 学習用の平均値を常に返すモデルの MAE
    を, 列ごとのずれの表 (evaluations/target_errors_<分割>.json. 1 行が
    1 つの正解の列) に, データセットを書き出したときの単位で書く関数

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

    # 絶対誤差の 1 件ごとの数の, 列ごとの平均. 対数などで変えた目的変数は
    # 元の単位に戻さないので, 元の単位の目印 (value_unit) は付けない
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
        " (mae) を正解の列ごとに、データセットを書き出したときの単位で"
        "数えた値。学習用の平均値を常に返すモデルの MAE (trivial_mae) と"
        "並べる。1 行が 1 つの正解の列。"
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

# 出力の部品: 文. 1 語ずつ生成する文 (戻し方 autoregressive). 正解は学習済みの
# モデルの tokenizer で番号にした文と注意のマスク, 出力は語彙ごとの logits
TEXT_CODE = '''

# 出力の部品: 文 (正解はレシピの tokenizer で番号にした文と注意のマスク,
# 出力は語彙ごとの logits). 戻し方はレシピの正解の文の手順の state の
# decoding で決まる. autoregressive は始まりの番号から 1 語ずつ生成し,
# ctc は入力の刻みごとに番号を出して, 続く同じ番号と空白を縮める

# 推論パッケージの出力の形 (ML-Inference の FORM_NAMES)
FORM = $form

# 出力の部品が足すモデルの入力の名前 (教師の文を番号にした並び. 1 語ずつ
# 生成する戻し方だけ)
DECODER_INPUT = "decoder_input_ids"

# 生成の手順 (ML-Inference の繰り返しの手順) と乱数の種 (greedy は乱数を
# 使わない)
PROCEDURE = "greedy"
PROCEDURE_SEED = 0

# 受け付ける文の戻し方 (レシピの正解の文の手順の state の decoding.
# 書いていない古いレシピは autoregressive)
DECODINGS = ("autoregressive", "ctc")

# 戻し方 ctc で, 文を出すノードに置く部品 (ML-ModelControl の部品の名前)
CTC_UNIT = $ctc_unit

# 戻し方 ctc で, 要る出力の刻みの数を確かめる分割と画面の名前
CTC_SPLITS = {"train": "学習用", "valid": "検証用", "test": "テスト用"}

# 入力の注意のマスクの名前 (ctc では, 音声の入力を 1 つだけ受けるので
# 止める)
MASK_INPUT = "attention_mask"

# 予測の例の表に書く件の数の上限
EXAMPLE_ROWS = 200

# 学習しない相手の名前に入れる文の文字数の上限 (長い文は切る)
ANSWER_CHARS = 30

# 判定の表の指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、誤った文字の数がモデルのほうが少ない文の数 "
    "(better_rows) と多い文の数 (worse_rows) です。"
)

# 参考に足す WER (誤った単語の数の割合) の指標と画面の名前 (ML-Quest の
# 指標の名前)
WORD_METRIC = "wer"
WORD_METRIC_NAME = $word_name

# 判定の表の説明に足す, WER の行の文
WORD_NOTE = (
    f"{WORD_METRIC_NAME} の行は参考の値です。学習用の正解の文が空白で単語に"
    "区切られているので添えました。判定と結論には使いません。差は行ごとの"
    "誤った単語の数 (挿入、削除、置き換えの数) の差の平均と標準偏差です。"
)


class NextLogits:
    def __init__(self, model: nn.Module, x: torch.Tensor):
        # モデルと, 生成の間は変わらないデータセットの入力. 最初に呼んだ
        # ときに控える, logits の形とデータを渡した入力の名前
        self.model = model
        self.x = x
        self.shape: Optional[tuple] = None
        self.names: list[str] = []

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """
        番号の並びから, 位置ごとの語彙の logits を返す関数

        Parameters
        ----------
        ids: torch.Tensor
            (件数, 長さ) の番号の並び

        Returns
        ----------
        logits: torch.Tensor
            (件数, 長さ, 語彙の数) の logits
        """
        logits, names, _ = text_logits(self.model, self.x, ids)
        if self.shape is None:
            self.shape = tuple(logits.shape)
            self.names = names

        return logits


def text_logits(
    model: nn.Module, x: torch.Tensor, ids: Optional[torch.Tensor]
) -> tuple[torch.Tensor, list[str], Optional[torch.Tensor]]:
    """
    データセットの入力と番号の並びを名前でモデルに渡し, logits を返す関数

    定義の入力の順は定義の書き方で変わるので, 位置でなく名前で渡す.
    データの入力が 2 つ以上 (学習済みのモデルの tokenizer で番号にした文の
    input_ids と attention_mask など) なら, ML-EDA の model_inputs の名前
    (INPUT_NAMES) で定義の入力に当てる. 1 つ (音声の特徴など) なら名前を
    問わず, 定義の入力から教師の並びを除いた 1 つに当てる

    Parameters
    ----------
    model: nn.Module
        ML-ModelControl で組み立てたモデル (input_names を持つ)
    x: torch.Tensor
        データセットの配列のバッチ
    ids: Optional[torch.Tensor]
        (件数, 長さ) の番号の並び (int64). 戻し方 ctc は教師の並びを
        渡さないので None

    Returns
    ----------
    found: tuple[torch.Tensor, list[str], Optional[torch.Tensor]]
        logits (出力が 2 つ以上なら lengths でない出力), データの入力を
        渡した定義の入力の名前の並び (ML-EDA の入力の順), 定義が返した
        件ごとの出力の長さ (出力 lengths. 無ければ None)

    Raises
    ----------
    ValueError
        モデルが入力の名前を持たない場合と, データの入力の数か名前が定義と
        合わない場合
    """
    # データの入力は定義の入力から教師の並びを除いたもの. 教師の並びを
    # 渡すのは 1 語ずつ生成する戻し方だけ
    given = list(getattr(model, "input_names", []))
    names = [name for name in given if name != DECODER_INPUT]
    values = [x[:, row] for row in INPUT_ROWS] if INPUT_ROWS else [x]
    if ids is None and (DECODER_INPUT in given or len(names) != len(values)):
        raise ValueError(
            "モデルの定義の入力を, データセットの入力 "
            f"{len(values)} つだけにしてください (CTC で文を出すモデルは "
            f"{DECODER_INPUT} を受けません). README の「次にすること」の 2 "
            "を見てください"
        )
    if ids is not None and (
        DECODER_INPUT not in given or len(names) != len(values)
    ):
        raise ValueError(
            "モデルの定義の入力を, データセットの入力 "
            f"{len(values)} つと {DECODER_INPUT} (教師の文の番号の並び) に"
            "してください. README の「次にすること」の 2 を見てください"
        )

    # 2 つ以上なら, 定義の入力の名前をデータセットの入力の名前にそろえる
    if len(values) > 1:
        if sorted(names) != sorted(INPUT_NAMES):
            raise ValueError(
                f"モデルの定義のデータの入力 {names} を, データセットの入力の"
                f"名前 {list(INPUT_NAMES)} にそろえてください. README の"
                "「次にすること」の 2 を見てください"
            )
        names = list(INPUT_NAMES)
    extra = {} if ids is None else {DECODER_INPUT: ids}
    output = model(**dict(zip(names, values)), **extra)
    lengths = None
    if isinstance(output, dict):
        lengths = output.get("lengths")
        output = next(value for key, value in output.items()
                      if key != "lengths")
    found = (output, names, lengths)

    return found


def output_width(dataset: Dataset, inputs: dict) -> int:
    """
    モデルの出力の大きさ (語彙の数) を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    inputs: dict
        ML-EDA の model_inputs の値 (outputs が語彙の数)

    Returns
    ----------
    width: int
        語彙の数
    """
    width = int(inputs["outputs"])

    return width


def unwritten_tokens(
    numbers: list, y_train: torch.Tensor, start: int
) -> list:
    """
    学習済みのモデルが選ばない番号から, 学習用の正解の文に出てくるものを除く関数

    Whisper は, 話した言葉を書くときに要らない記号 (かっこ, 引用符, 等号など)
    を選ばない番号に入れている. 除かないと, プログラムや SVG のように記号を
    含む文を, 正しく学んだモデルでも書けない

    Parameters
    ----------
    numbers: list
        学習済みのモデルの生成の設定の, 選ばない番号の並び
    y_train: torch.Tensor
        学習用の分割の正解 (件数, 2, 並びの長さ). 番号の並びと注意のマスク
    start: int
        先頭の始まりの番号の数 (文に入らないので見ない)

    Returns
    ----------
    kept: list
        学習用の正解の文に 1 度も出てこない番号の並び
    """
    ids, mask = y_train[:, 0, start:], y_train[:, 1, start:]
    written = set(ids[mask > 0].unique().tolist())
    kept = [number for number in numbers if number not in written]

    return kept


def suppressed_tokens(model: str, revision: Optional[str]) -> tuple:
    """
    学習済みのモデルの生成の設定から, 選ばない番号と最初の 1 語でだけ選ばない
    番号を読む関数

    Parameters
    ----------
    model: str
        学習済みのモデルの名前か保存したディレクトリ
    revision: Optional[str]
        バージョン (None は既定)

    Returns
    ----------
    found: tuple
        選ばない番号の並びと, 最初の 1 語でだけ選ばない番号の並び (生成の
        設定が無ければモデルの設定から. どちらにも無ければ空). 選ばない
        番号には, 禁じる並び (bad_words_ids) のうち番号 1 つだけのものも
        入れる (Marian の詰め物の番号など)
    """
    # 生成の設定 (無ければモデルの設定) の suppress_tokens など
    options = {} if revision is None else {"revision": revision}
    try:
        config: Any = GenerationConfig.from_pretrained(model, **options)
    except OSError:
        config = AutoConfig.from_pretrained(model, **options)
    suppress = list(getattr(config, "suppress_tokens", None) or [])
    suppress += [int(words[0])
                 for words in getattr(config, "bad_words_ids", None) or []
                 if len(words) == 1 and int(words[0]) not in suppress]
    found = (suppress,
             list(getattr(config, "begin_suppress_tokens", None) or []))

    return found


def target_state(
    dataset: Dataset, y_train: torch.Tensor, width: int
) -> dict:
    """
    レシピの正解の文の手順と学習用の分割の正解から, 部品が使う値を
    求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (レシピの正解の文の手順の state)
    y_train: torch.Tensor
        学習用の分割の正解 (件数, 2, 並びの長さ). 番号の並びと注意の
        マスク
    width: int
        モデルの出力の大きさ (語彙の数)

    Returns
    ----------
    state: dict
        語彙の数 (width), tokenizer の名前とバージョン (model,
        revision), tokenizer, 戻し方 (decoding), 学習しない相手の答え
        (answer), 正解の文が空白で単語に区切られているか (spaced.
        spaced_texts). autoregressive は, 始まりの番号 (prefix. ML-EDA が
        tokenizer の先頭の番号か, モデルの設定の始まりの番号 start から
        決めたもの), 終わりの番号 (eos), 選ばない番号 (suppress. 学習用の
        正解に出てくるものは除く. begin_suppress は最初の 1 語だけ), 生成
        する番号の数 (steps) も. ctc は, 空白の番号 (blank), 分割ごとの
        1 件ごとに要る出力の刻みの数 (needs. ctc_needs), 空の prefix と
        None の eos も

    Raises
    ----------
    ValueError
        レシピに正解の文の手順が無い場合, 知らない戻し方の場合, ctc で
        空白の番号が無い場合, tokenizer が始まりの番号を持たない場合,
        生成できる番号が残らない場合
    """
    # 正解の文の手順が当てはめた値 (ML-EDA の pretrained_tokenizer)
    steps = (getattr(dataset, "recipe", None) or {}).get("target_steps")
    if not steps:
        raise ValueError(
            "データセットのレシピに正解の文の手順 (target_steps の "
            "pretrained_tokenizer) がありません. README の「次にすること」の"
            " 1 で, 正解の文を番号にしてデータセットを書き出してください"
        )
    found = dict(steps[-1]["state"])
    model, revision = str(found["model"]), found.get("revision")
    options = {} if revision is None else {"revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(model, **options)
    decoding = str(found.get("decoding") or "autoregressive")
    if decoding not in DECODINGS:
        raise ValueError(
            f"データセットのレシピの正解の文の戻し方 (decoding) が "
            f"{decoding} です. 今のテンプレートが書き出せる戻し方は "
            f"{', '.join(DECODINGS)} なので, 新しいバージョンの ML-EDA で"
            "データセットを書き出し直してください"
        )
    state = {"width": width, "model": model, "revision": revision,
             "tokenizer": tokenizer, "decoding": decoding}
    if decoding == "ctc":
        state.update(ctc_state(found, dataset))
    else:
        state.update(generation_state(found, model, revision))
        state["suppress"] = unwritten_tokens(
            state["suppress"], y_train, len(state["prefix"])
        )

    # 学習しない相手は, 学習用で最も多い正解の文を常に返すモデル. WER を
    # 参考に足すかも, 同じ学習用の正解の文で決める
    texts = target_texts(y_train, state)
    state["answer"] = text_rivals(texts)
    state["spaced"] = spaced_texts(texts)

    return state


def ctc_state(found: dict, dataset: Dataset) -> dict:
    """
    戻し方 ctc で部品が使う値を, レシピの正解の文の手順の state と分割の
    正解から求める関数

    Parameters
    ----------
    found: dict
        レシピの正解の文の手順の state
    dataset: Dataset
        ML-EDA のデータセット (分割ごとの正解)

    Returns
    ----------
    state: dict
        空白の番号 (blank), 分割ごとの 1 件ごとに要る出力の刻みの数
        (needs. ctc_needs の値の list), 空の始まりの番号 (prefix) と
        None の終わりの番号 (eos)

    Raises
    ----------
    ValueError
        データセットの入力に注意のマスクがある場合と, 空白の番号が無い
        場合
    """
    # テンプレートの約束は音声の入力を名前を問わない 1 つとするので, 特徴の抽出が
    # 注意のマスクも返すモデルはまだ使えない
    if MASK_INPUT in INPUT_NAMES:
        raise ValueError(
            "データセットの入力に, 音声の特徴の他に注意のマスク "
            f"({MASK_INPUT}) があります. 今のテンプレートは音声の入力を 1 つだけ"
            "受けるので, 特徴の抽出が注意のマスクを返す学習済みのモデル "
            "(wav2vec2-large-lv60 など) はまだ使えません. データの分析の"
            "段階で, 注意のマスクを返さない学習済みのモデル "
            "(facebook/wav2vec2-base-960h など) を選んでください"
        )

    # ML-EDA は ctc で始まりと終わりの番号を足さず, 詰め物の番号を空白に
    # 兼ねて blank に書く. 書いていないレシピは詰め物の番号で埋めない
    # (推論パッケージも埋めないので, 学習と推論で空白が食い違わないため)
    blank = found.get("blank")
    if blank is None:
        raise ValueError(
            "データセットのレシピの正解の文の手順に, CTC の空白の番号 "
            "(blank) がありません. 新しいバージョンの ML-EDA でデータセットを"
            "書き出し直してください"
        )
    needs = {split: ctc_needs(dataset.tensors(split)[1]).tolist()
             for split in CTC_SPLITS if split in dataset.frames}
    state = {"blank": int(blank), "needs": needs, "prefix": [],
             "eos": None}

    return state


def ctc_needs(y: torch.Tensor) -> torch.Tensor:
    """
    CTC で正解の文を出すのに, 1 件ごとに要る出力の刻みの数を求める関数

    CTC は続く同じ番号の間に空白を 1 つ挟まないと 1 つに縮むので, 要る
    刻みは正解の番号の数に, 続く同じ番号の組の数を足した数

    Parameters
    ----------
    y: torch.Tensor
        正解 (件数, 2, 並びの長さ)

    Returns
    ----------
    needs: torch.Tensor
        (件数,) の int64 の刻みの数
    """
    ids, mask = y[:, 0], y[:, 1] > 0
    repeats = ((ids[:, 1:] == ids[:, :-1]) & mask[:, 1:]
               & mask[:, :-1]).sum(dim=1)
    needs = (mask.sum(dim=1) + repeats).to(torch.long)

    return needs


def generation_state(
    found: dict, model: str, revision: Optional[str]
) -> dict:
    """
    戻し方 autoregressive で部品が使う値 (生成の始まりと終わりの番号,
    選ばない番号, 生成する番号の数) を求める関数

    Parameters
    ----------
    found: dict
        レシピの正解の文の手順の state
    model: str
        tokenizer の名前か保存したディレクトリ
    revision: Optional[str]
        バージョン (None は既定)

    Returns
    ----------
    state: dict
        prefix, eos, suppress, begin_suppress, steps

    Raises
    ----------
    ValueError
        tokenizer が始まりの番号を持たない場合と, 生成できる番号が残らない
        場合
    """
    prefix = [int(number) for number in found["prefix"]]
    eos = found.get("eos")
    if not prefix:
        raise ValueError(
            f"正解の文を番号にした tokenizer ({model}) も, そのモデルの設定 "
            "(decoder_start_token_id) も, 生成の始まりの番号を持ちません. "
            "1 語ずつ生成するモデルなら, どちらかが始まりの番号を持つ学習済みの"
            "モデルを選んでください. CTC で文を出すモデルなら, 設定の "
            "architectures が ForCTC で終わる (CTC の頭を持つ) モデルを"
            "選んでください"
        )

    # 正解の並びの長さとモデルの上限に収まる, 生成する番号の数
    options = {} if revision is None else {"revision": revision}
    limit = getattr(AutoConfig.from_pretrained(model, **options),
                    "max_target_positions", None)
    length = int(found["length"])
    count = min(length, int(limit or length)) - len(prefix)
    if count < 1:
        raise ValueError(
            f"始まりの番号 {len(prefix)} 個の後に生成できる番号が残りません."
            " 正解の文を番号にする手順で, 並びの長さを増やしてください"
        )
    suppress, begin = suppressed_tokens(model, revision)
    state = {
        "prefix": prefix, "eos": eos,
        "suppress": [number for number in suppress if number != eos],
        "begin_suppress": begin, "steps": count,
    }

    return state


def target_texts(y: torch.Tensor, state: dict) -> list[str]:
    """
    正解の番号の並びを, 予測と同じ tokenizer で文にする関数

    Parameters
    ----------
    y: torch.Tensor
        正解 (件数, 2, 並びの長さ)
    state: dict
        target_state の値

    Returns
    ----------
    texts: list[str]
        正解の文 (autoregressive は始まりの番号の後から終わりの番号の
        前まで. ctc はマスクが 1 の番号を縮めずに文にする. 続く同じ文字を
        1 つにすると正解が変わるため)
    """
    if state["decoding"] == "ctc":
        texts = [pretrained_text(row[mask > 0].tolist(), state["tokenizer"])
                 for row, mask in zip(y[:, 0], y[:, 1])]
        return texts
    texts = [pretrained_text(row.tolist(), state["tokenizer"],
                             start=len(state["prefix"]), eos=state["eos"])
             for row in y[:, 0]]

    return texts


def train_target(y: torch.Tensor, state: dict) -> tuple:
    """
    正解を, 学習の loss に渡す形にする関数

    Parameters
    ----------
    y: torch.Tensor
        正解 (件数, 2, 並びの長さ)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    targets: tuple
        番号の並びと注意のマスク (どちらも (件数, 並びの長さ))
    """
    targets = (y[:, 0], y[:, 1])

    return targets


def forward(
    model: nn.Module, x: torch.Tensor, targets: tuple, state: dict
) -> Any:
    """
    学習の 1 バッチでモデルを呼ぶ関数

    autoregressive は教師の並びを 1 つずらして渡し, ctc はデータの入力
    だけを渡す

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    x: torch.Tensor
        データセットの配列のバッチ
    targets: tuple
        番号の並びと注意のマスク
    state: dict
        target_state の値 (戻し方)

    Returns
    ----------
    output: Any
        autoregressive は (件数, 並びの長さ - 1, 語彙の数) の logits (位置
        t は t + 1 番目の番号の予測). ctc は (件数, 刻み, 語彙の数) の
        logits と件ごとの出力の長さ (output_lengths) の組
    """
    if state["decoding"] == "ctc":
        logits, _, lengths = text_logits(model, x, None)
        output = (logits, output_lengths(logits, lengths))
        return output
    output, _, _ = text_logits(model, x, targets[0][:, :-1])

    return output


def output_lengths(
    logits: torch.Tensor, lengths: Optional[torch.Tensor]
) -> torch.Tensor:
    """
    戻し方 ctc で, 件ごとの有効な出力の長さを求める関数

    定義が lengths を返せばそれを使う. 返さなければ, 長さをそろえた入力と
    して全ての刻みを有効とする (詰めた無音は空白として学ぶ)

    Parameters
    ----------
    logits: torch.Tensor
        (件数, 刻み, 語彙の数) の logits
    lengths: Optional[torch.Tensor]
        定義が返した件ごとの出力の長さ (無ければ None)

    Returns
    ----------
    found: torch.Tensor
        (件数,) の int64 の長さ (1 以上, 刻みの数以下)
    """
    steps = logits.shape[1]
    if lengths is not None:
        found = lengths.to(torch.long).clamp(1, steps)
        return found
    found = torch.full((len(logits),), steps, dtype=torch.long,
                       device=logits.device)

    return found


def predict(model: nn.Module, x: torch.Tensor, state: dict) -> dict:
    """
    予測の番号の並びを出す関数

    autoregressive は始まりの番号から 1 語ずつ生成し, ctc はモデルを
    1 回呼んで刻みごとに最も大きい番号を取る

    Parameters
    ----------
    model: nn.Module
        モデル (評価の状態)
    x: torch.Tensor
        データセットの配列のバッチ
    state: dict
        target_state の値

    Returns
    ----------
    output: dict
        ids (autoregressive は始まりの番号を含む生成した番号の並び, ctc は
        刻みごとの番号), shape (最初に呼んだときの logits の形), inputs
        (データの入力の名前). ctc は件ごとの出力の長さ (lengths) も
    """
    if state["decoding"] == "ctc":
        logits, names, lengths = text_logits(model, x, None)
        output = {"ids": logits.argmax(dim=-1), "shape": tuple(logits.shape),
                  "inputs": names,
                  "lengths": output_lengths(logits, lengths)}
        return output

    # 始まりの番号を入力と同じデバイスへ移動
    caller = NextLogits(model, x)
    start = fixed_start(state["prefix"], len(x)).to(x.device)
    ids = run_procedure(
        PROCEDURE, caller, start, state["steps"],
        make_generator(PROCEDURE_SEED), eos=state["eos"],
        suppress=state["suppress"], begin_suppress=state["begin_suppress"]
    )
    output = {"ids": ids, "shape": caller.shape, "inputs": caller.names}

    return output


def batch_values(output: Any, targets: tuple, state: dict) -> dict:
    """
    1 バッチ分の loss を求める関数

    autoregressive は位置ごとの交差エントロピーで, 詰め物と始まりの番号の
    位置は外す (始まりの番号は推論で与えるので学ばせない). ctc は CTC loss

    Parameters
    ----------
    output: Any
        forward の出力
    targets: tuple
        番号の並びと注意のマスク
    state: dict
        target_state の値 (戻し方, 始まりの番号の数, 空白の番号)

    Returns
    ----------
    outputs: dict
        loss
    """
    ids, mask = targets
    if state["decoding"] == "ctc":
        # 正解の長さはマスクの和. 刻みが足りない件は 0 にする (学習用に
        # その件があれば, 1 バッチの確認で先に止める)
        logits, lengths = output
        log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
        loss = nn.functional.ctc_loss(
            log_probs, ids, lengths, mask.sum(dim=1).to(torch.long),
            blank=state["blank"], zero_infinity=True
        )
        outputs = {"loss": loss}
        return outputs

    # 位置 t の予測の正解は t + 1 番目の番号
    labels = ids[:, 1:]
    places = torch.arange(labels.shape[1], device=labels.device)
    kept = (mask[:, 1:] > 0) & (places >= len(state["prefix"]) - 1)
    ce = nn.CrossEntropyLoss(reduction="none")
    losses = ce(output.reshape(-1, output.shape[-1]), labels.reshape(-1))
    weights = kept.reshape(-1).to(losses.dtype)
    loss = (losses * weights).sum() / weights.sum().clamp(min=1)
    outputs = {"loss": loss}

    return outputs


def decode(output: dict, state: dict) -> list[str]:
    """
    予測の番号の並びを, レシピの tokenizer で文に戻す関数

    Parameters
    ----------
    output: dict
        predict の出力
    state: dict
        target_state の値

    Returns
    ----------
    texts: list[str]
        1 件ごとの文 (ctc は有効な長さまでの番号の, 続く同じ番号と空白を
        縮めてから文にする)
    """
    if state["decoding"] == "ctc":
        texts = [pretrained_text(row[:int(length)].tolist(),
                                 state["tokenizer"], blank=state["blank"])
                 for row, length in zip(output["ids"].cpu(),
                                        output["lengths"].cpu())]
        return texts
    texts = [pretrained_text(row.tolist(), state["tokenizer"],
                             start=len(state["prefix"]), eos=state["eos"])
             for row in output["ids"].cpu()]

    return texts


def join_predictions(parts: list, state: dict) -> list[str]:
    """
    バッチごとの予測の文をつなぐ関数

    Parameters
    ----------
    parts: list
        decode の文の並びの並び
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    texts: list[str]
        分割の全ての件の文
    """
    texts = [text for part in parts for text in part]

    return texts


def item_values(
    prediction: list, target: torch.Tensor, metric: str, state: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    1 件ごとの, 誤った文字か単語の数と, 正解の文字か単語の数を求める関数

    Parameters
    ----------
    prediction: list
        予測の文
    target: torch.Tensor
        正解 (件数, 2, 並びの長さ)
    metric: str
        指標 (cer か, 参考の wer)
    state: dict
        target_state の値

    Returns
    ----------
    values: tuple[np.ndarray, np.ndarray]
        (件数, 1) の分子と分母. cer は誤った文字の数と正解の文字の数
        (ML-Inference の text_errors), wer は誤った単語の数と正解の単語の
        数 (word_errors)
    """
    truth = target_texts(target, state)
    if metric == WORD_METRIC:
        errors, lengths = word_errors(list(prediction), truth)
    else:
        errors, lengths = text_errors(list(prediction), truth)
    values = (errors.reshape(-1, 1), lengths.reshape(-1, 1))

    return values


def metric_value(
    numerators: np.ndarray, denominators: np.ndarray, metric: str
) -> float:
    """
    誤った文字か単語の数の和を, 正解の文字か単語の数の和で割る関数

    Parameters
    ----------
    numerators: np.ndarray
        1 件ごとの誤った文字か単語の数
    denominators: np.ndarray
        1 件ごとの正解の文字か単語の数
    metric: str
        指標 (cer か, 参考の wer)

    Returns
    ----------
    value: float
        CER か WER

    Raises
    ----------
    ValueError
        正解の文字か単語が 1 つも無い場合
    """
    total = float(np.sum(denominators))
    if total == 0:
        unit, name = (("単語", WORD_METRIC_NAME) if metric == WORD_METRIC
                      else ("文字", "CER"))
        raise ValueError(
            f"正解の文に{unit}が 1 つも無いので, {name} を数えられません"
        )
    value = float(np.sum(numerators)) / total

    return value


def rivals(state: dict) -> list[dict]:
    """
    選んだ指標で比べる, 学習しない相手を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (学習用で最も多い正解の文)

    Returns
    ----------
    found: list[dict]
        学習用で最も多い正解の文を常に返すモデルの 1 つ (名前, 呼べる
        もの, 答え, 比べる正解の列)
    """
    answer = state["answer"]
    shown = answer
    if len(answer) > ANSWER_CHARS:
        shown = answer[:ANSWER_CHARS] + "…"
    found = [{"name": f"常に学習用で最も多い文「{shown}」を返すモデル",
              "caller": ConstantCaller(answer), "answer": answer,
              "column": None}]

    return found


def row_extras(prediction: list, target: torch.Tensor, state: dict) -> dict:
    """
    判定の表の指標のある行に添える値を求める関数

    Parameters
    ----------
    prediction: list
        予測の文 (使わない)
    target: torch.Tensor
        正解 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    extras: dict
        空 (文には添える値が無い)
    """
    extras: dict = {}

    return extras


def reference_metrics(state: dict) -> list[dict]:
    """
    判定の表とテスト用の評価に参考として足す指標を返す関数

    判定と結論は CER で決める. CER はどの言語の文も同じように数えられる
    ためで, WER (誤った単語の数の割合) は, 空白で単語に区切られた文のとき
    だけ参考に添える (日本語や中国語の文を単語に分ける道具は足さない)

    Parameters
    ----------
    state: dict
        target_state の値 (spaced)

    Returns
    ----------
    found: list[dict]
        学習用の正解の文が空白で単語に区切られていれば WER の 1 つ (指標
        metric, 画面の名前 name, 判定の表の説明に足す文 note). 区切られて
        いなければ空
    """
    found: list[dict] = []
    if state.get("spaced"):
        # 表の行で参考と分かるよう, 名前に「(参考)」を付ける (評価の表は
        # 判定の表の行をそのまま並べるため)
        found.append({"metric": WORD_METRIC,
                      "name": f"{WORD_METRIC_NAME} (参考)",
                      "note": WORD_NOTE})

    return found


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list
) -> list[dict]:
    """
    判定の表の, 指標の無い行 (誤った文字の数で文ごとに比べた行) を作る
    関数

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
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        学習しない相手と足した相手ごとに, 誤った文字の数がモデルのほうが
        少ない文 (better_rows) と多い文 (worse_rows) の数の 1 行
    """
    # 指標のある行と同じ数え方の, 1 件ごとの誤った文字の数
    errors, _ = count_items(caller, dataset, split, "cer", state)
    rows = []
    found = [*((item, "constant", item["answer"]) for item in rivals(state)),
             *((item, item["kind"], None) for item in added)]
    for item, kind, answer in found:
        rival, _ = count_items(item["caller"], dataset, split, "cer", state)
        rows.append({
            "rows": int(errors.shape[0]),
            "better_rows": int((errors[:, 0] < rival[:, 0]).sum()),
            "worse_rows": int((errors[:, 0] > rival[:, 0]).sum()),
            "trivial_answer": answer, "trivial_name": item["name"],
            "trivial_kind": kind,
        })

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    予測した文と正解の文を並べた予測の例の表 (evaluations/text_examples_
    <分割>.json. 1 行が 1 件) を書く関数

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
    # 件が無ければ書かずに終了
    _, y = dataset.tensors(split)
    if len(y) == 0:
        return
    texts = caller.predictions(dataset, split)
    truth = target_texts(y, state)
    errors, lengths = text_errors(list(texts), truth)
    rows = [
        {"target": target, "prediction": text, "errors": float(error),
         "characters": float(length)}
        for target, text, error, length in zip(truth, texts, errors,
                                               lengths)
    ][:EXAMPLE_ROWS]
    save_evaluation(
        experiment, f"text_examples_{split}", rows, split,
        better={"errors": "lower"},
        description=f"{TRIVIAL_SPLITS[split]}の分割で、正解の文 (target) "
        "とモデルが出した文 (prediction) を並べた表。errors は誤った文字の"
        "数 (挿入、削除、置き換えの数)、characters は正解の文字の数。"
        f"1 行が 1 件で、初めの {EXAMPLE_ROWS} 件まで。"
    )


def decoding_of(cfg: Any) -> Any:
    """
    古い config に書いた文の戻し方 (output.decoding) を返す関数

    Parameters
    ----------
    cfg: Any
        config

    Returns
    ----------
    decoding: Any
        戻し方 (書いていなければ None. 今のテンプレートは書かない)
    """
    output = cfg.get("output") if hasattr(cfg, "get") else None
    decoding = output.get("decoding") if hasattr(output, "get") else None

    return decoding


def text_node(spec: Path) -> Optional[dict]:
    """
    定義の最初の出力を出すノードの, 部品と学習済みのモデルの名前とバージョンを
    返す関数

    Parameters
    ----------
    spec: Path
        プロジェクトのモデルの定義

    Returns
    ----------
    node: Optional[dict]
        name (ノードの名前), unit (部品の名前), model (model_name か
        name. 無ければ None), revision (書かなければ main). 出力の
        ノードが定義に無ければ None
    """
    # 出力の出どころは「ノード:ポート」か「ノード」
    loaded = load_spec(spec)
    outputs = [str(value) for key, value in loaded["outputs"].items()
               if key != "lengths"]
    name = outputs[0].split(":")[0] if outputs else None
    if name not in loaded["nodes"]:
        return None
    found = loaded["nodes"][name] or {}
    params = found.get("params") or {}
    model = params.get("model_name") or params.get("name")
    node = {"name": name, "unit": str(found.get("unit")),
            "model": None if model is None else str(model),
            "revision": str(params.get("revision") or "main")}

    return node


def check_output(
    output: dict, x: torch.Tensor, spec: Path, cfg: Any, state: dict
) -> tuple[Optional[str], dict]:
    """
    1 バッチの確認で, 出力の形, 文の戻し方, 正解の tokenizer と文を出す
    ノードの組が合うかを確かめる関数

    Parameters
    ----------
    output: dict
        1 バッチの predict の出力
    x: torch.Tensor
        そのバッチの入力 (使わない)
    spec: Path
        プロジェクトのモデルの定義 (文を出すノード)
    cfg: Any
        config (古い config に残った文の戻し方)
    state: dict
        target_state の値 (語彙の数, 戻し方, tokenizer の名前と
        バージョン. ctc は分割ごとの要る刻みの数)

    Returns
    ----------
    found: tuple[Optional[str], dict]
        合わなければ何をどう直すかの文 (合えば None) と, state に足す値
        (データの入力の名前と, train.log に書く注意の文 note. 注意は,
        バージョンを比べられない場合と, ctc で検証用かテスト用に刻みの
        足りない件がある場合)
    """
    # 戻し方はレシピで決まる. 古い config に書いた値はレシピと同じときだけ
    # 受ける
    decoding = state["decoding"]
    written = decoding_of(cfg)
    if written is not None and written != decoding:
        problem = (f"config の output.decoding が {written} ですが, "
                   "データセットのレシピの正解の文の戻し方は "
                   f"{decoding} です. 戻し方はレシピ (正解の文を番号にした"
                   "学習済みのモデル) で決まるので, config から "
                   "output.decoding の行を消してください")
        return problem, {}

    # 1 件の出力は (並びの長さか刻み, 語彙の数) の並び
    shape, width = output["shape"] or (), state["width"]
    if len(shape) != 3 or shape[-1] != width:
        problem = (f"モデルの出力の形 {list(shape)} が, (件数, 並びの長さ, "
                   f"語彙の数 {width}) と合いません. README の「次にする"
                   "こと」の 2 で, 出力を語彙ごとの logits にしてください")
        return problem, {}
    found = {"inputs": list(output["inputs"])}
    notes = []
    if decoding == "ctc":
        problem, notes = steps_problem(shape[1], state["needs"])
        if problem is not None:
            return problem, {}

    # 文を出すノードの部品は戻し方に合うもの. 正解の tokenizer はノードの
    # 学習済みのモデルと同じもの
    node = text_node(spec)
    problem = None if node is None else unit_problem(decoding, node)
    if problem is None and node is not None and node["model"] is not None:
        problem, note = model_problem(state["model"], state["revision"],
                                      node)
        notes += [] if note is None else [note]
    if notes:
        found["note"] = "\\n".join(notes)

    return problem, found


def steps_problem(
    steps: int, needs: dict
) -> tuple[Optional[str], list[str]]:
    """
    戻し方 ctc で, 出力の刻みの数が正解の文を出すのに足りるかを分割ごとに
    確かめる関数

    学習用に足りない件があれば止める (その件は学べず, CTC loss が 0 に
    なって黙って抜けるため). 検証用とテスト用は止めず, 足りない件の数を
    注意にする. その件も CER では正解と違う文として数えるので判定は甘く
    ならず, 止めると評価に使う分割から難しい件を除くよう促すことになる
    ため

    Parameters
    ----------
    steps: int
        モデルの出力の刻みの数
    needs: dict
        分割ごとの 1 件ごとに要る刻みの数 (ctc_needs)

    Returns
    ----------
    found: tuple[Optional[str], list[str]]
        止める文 (学習用に足りない件があれば. 無ければ None) と,
        train.log に書く注意の文の並び
    """
    short = {split: sum(1 for need in values if need > steps)
             for split, values in needs.items()}
    if short.get("train"):
        most = max(needs["train"])
        problem = (f"モデルの出力の刻みの数 {steps} では, 学習用の "
                   f"{short['train']} 件の正解の文を CTC で出せません (最も"
                   f"多い件で {most} 刻み要ります. 続く同じ文字の間に空白が"
                   "要るため). データの分析の段階で, 特徴の抽出の秒を長く"
                   "するか, 長い文の件を除いてください")
        return problem, []
    notes = [f"{CTC_SPLITS[split]}の {count} 件は, 正解の文を出すのに出力の"
             f"刻み {steps} では足りません. その件の loss は 0 として "
             f"{split}/loss に入り, CER には正解と違う文として入ります"
             for split, count in short.items() if count]
    found = (None, notes)

    return found


def unit_problem(decoding: str, node: dict) -> Optional[str]:
    """
    文を出すノードの部品が, レシピの文の戻し方に合うかを確かめる関数

    Parameters
    ----------
    decoding: str
        レシピの文の戻し方
    node: dict
        text_node の値

    Returns
    ----------
    problem: Optional[str]
        合わなければ直し方の文 (ctc で部品が CTC_UNIT でない場合と,
        autoregressive で部品が CTC_UNIT の場合). 合えば None
    """
    problem = None
    if decoding == "ctc" and node["unit"] != CTC_UNIT:
        problem = (f"データセットのレシピの正解の文の戻し方は ctc (CTC で"
                   f"文を出す学習済みのモデル) ですが, 文を出すノード "
                   f"{node['name']} の部品は {node['unit']} です. ノードの"
                   f"部品を {CTC_UNIT} にしてください")
    elif decoding != "ctc" and node["unit"] == CTC_UNIT:
        problem = (f"文を出すノード {node['name']} の部品は {CTC_UNIT} "
                   "ですが, データセットのレシピの正解の文の戻し方は "
                   f"{decoding} (1 語ずつ生成する) です. 正解の文を番号に"
                   "する手順のモデルを, 設定の architectures が ForCTC で"
                   "終わる (CTC の頭を持つ) 学習済みのモデルにしてください")

    return problem


def same_model(left: str, right: str) -> bool:
    """
    学習済みのモデルの名前が同じかを返す関数 (保存したディレクトリは場所で
    比べる)

    Parameters
    ----------
    left: str
        名前か保存したディレクトリ
    right: str
        名前か保存したディレクトリ

    Returns
    ----------
    same: bool
        同じ名前か同じディレクトリなら True
    """
    folders = [Path(name).expanduser() for name in (left, right)]
    if all(folder.is_dir() for folder in folders):
        same = folders[0].resolve() == folders[1].resolve()
        return same
    same = left == right

    return same


def model_problem(
    model: str, revision: Optional[str], node: dict
) -> tuple[Optional[str], Optional[str]]:
    """
    正解の文の tokenizer の名前とバージョンを, 文を出すノードの学習済みの
    モデルと比べる関数

    Parameters
    ----------
    model: str
        tokenizer の名前か保存したディレクトリ
    revision: Optional[str]
        tokenizer のバージョン (None は main)
    node: dict
        text_node の値

    Returns
    ----------
    found: tuple[Optional[str], Optional[str]]
        止める文 (名前が違う場合と, どちらもハッシュで違う場合) と,
        バージョンを比べられない場合に train.log に書く注意の文
    """
    # 名前が違えば止め, バージョンはどちらもハッシュ (16 進の 40 文字) の
    # ときだけ比べる (作り方の部品の recipe_problem と同じ決まり)
    if not same_model(model, node["model"]):
        problem = (f"正解の文を番号にした tokenizer ({model}) と, 文を出す"
                   f"ノード {node['name']} の学習済みのモデル ({node['model']})"
                   " が違います. 正解の文の手順か, ノードの model_name の"
                   "どちらかを直してください")
        return problem, None
    text = str(revision or "main")
    commits = [len(value) == 40 and all(char in "0123456789abcdef"
                                        for char in value)
               for value in (text, node["revision"])]
    if not all(commits):
        note = (f"正解の文の tokenizer のバージョン ({text}) と, ノード "
                f"{node['name']} のバージョン ({node['revision']}) が同じか"
                "を確かめられません. どちらもコミットのハッシュに固定する"
                "ことを勧めます")
        return None, note
    problem = None
    if node["revision"] != text:
        problem = (f"正解の文を番号にした tokenizer のバージョン ({text}) "
                   f"と, ノード {node['name']} のバージョン "
                   f"({node['revision']}) が違います. どちらかを同じハッシュ"
                   "にしてください")
    found = (problem, None)

    return found


def bundle_options(state: dict) -> dict:
    """
    推論パッケージを作るときの, 出力の形, 入力の渡し方, 手順か戻す処理の
    設定を返す関数

    Parameters
    ----------
    state: dict
        target_state の値と, 1 バッチの確認で足した値 (データの入力の
        名前)

    Returns
    ----------
    options: dict
        ML-Inference の make_bundle の form と inputs (データの入力は件の
        中身). autoregressive は, 教師の並びを始まりの番号から渡し,
        procedure (手順, 生成する番号の数, 種, 終わりの番号と選ばない
        番号) を足す. ctc は手順を持たず (入力にそろう出力), 出力の設定
        output_options に空白の番号 (blank) を足す
    """
    rows = INPUT_ROWS or [None]
    inputs: dict = {
        name: ({"source": "items"} if row is None
               else {"source": "items", "row": row})
        for name, row in zip(state["inputs"], rows)
    }
    if state["decoding"] == "ctc":
        options = {"form": FORM, "inputs": inputs,
                   "output_options": {"blank": state["blank"]}}
        return options
    inputs[DECODER_INPUT] = {"source": "state", "prepend": state["prefix"]}
    options = {
        "form": FORM, "inputs": inputs,
        "procedure": {
            "name": PROCEDURE, "steps": state["steps"],
            "seed": PROCEDURE_SEED,
            "options": {"eos": state["eos"], "suppress": state["suppress"],
                        "begin_suppress": state["begin_suppress"]},
        },
    }

    return options
'''

# 出力の部品: 時間の区間. 出力は刻みごとのクラスの logits, 学習の正解は
# データの分析の段階が刻みごとのクラスにした 0 と 1 の並び, 数える正解は
# 分割の表の区間の秒
SEGMENTS_CODE = '''

# 出力の部品: 時間の区間 (出力は刻みごとのクラスの logits. 学習の正解は
# レシピの segment_frames が刻みごとのクラスにした 0 と 1 の並びで, 判定の
# 表とテスト用の評価は分割の表の区間の秒で数える)

# 推論パッケージの出力の形 (ML-Inference の FORM_NAMES)
FORM = $form

# 区間を刻みごとのクラスにした正解の種類 (ML-EDA の model_inputs の
# target_kind)
SEGMENT_KIND = "segments"

# 入力の注意のマスクの名前 (音声の入力を 1 つだけ受けるので止める)
MASK_INPUT = "attention_mask"

# 区間を数える分割と画面の名前
SEGMENT_SPLITS = {"train": "学習用", "valid": "検証用", "test": "テスト用"}

# 正解の刻みをモデルの刻みに合わせるときに, 半分とみなす秒の幅 (刻みの
# 境目の丸めの差)
HALF_TOLERANCE = 1e-6

# 正解の刻みとモデルの刻みの重なりの行列の控え. 鍵は正解の刻みの数, モデル
# の刻みの数, そろえた秒, 正解の刻みの秒, 機器 (モデルの刻みの数は学習の
# 間変わらないので, 1 度作って使い回す)
FRAME_WEIGHTS: dict = {}

# 判定の表の指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、誤った秒がモデルのほうが短い件の数 (better_rows) と"
    "長い件の数 (worse_rows) です。"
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
        区間のクラスの数
    """
    width = int(inputs["outputs"])

    return width


def target_state(
    dataset: Dataset, y_train: torch.Tensor, width: int
) -> dict:
    """
    データセットの区間の正解の刻みと学習用の分割の正解から, 部品が使う
    値を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (書き出した場所と分割の表)
    y_train: torch.Tensor
        学習用の分割の正解 (件数, 正解の刻みの数, クラスの数) の 0 と 1
    width: int
        モデルの出力の大きさ (クラスの数)

    Returns
    ----------
    state: dict
        クラスの数 (width), クラスの名前 (classes), 音声をそろえた秒
        (seconds), 正解の刻みの秒 (source_step), 学習しない相手の答え
        (answer. 区間の並び) とそのラベル (answer_labels. 区間を出さない
        なら空), 分割ごとの, そろえた秒より後ろにかかる区間の数
        (outside) と, そろえた秒までに正解の区間が 1 秒も無い, 判定に
        使わない分割 (empty)

    Raises
    ----------
    ValueError
        レシピに区間の正解の手順が無い場合, ML-EDA が正解の刻みを返さない
        場合, データセットの入力に注意のマスクがある場合と, 判定に使う
        分割にそろえた秒までの正解の区間が 1 秒も無い場合
    """
    # 区間を刻みにした正解のクラス, 刻みの秒, そろえた秒 (ML-EDA の
    # model_inputs が, 書き出しと同じ値をレシピの当てはめた値から返す)
    inputs = model_inputs(dataset.path)
    if inputs.get("target_kind") != SEGMENT_KIND:
        raise ValueError(
            "データセットのレシピに, 区間を刻みごとのクラスにする正解の手順 "
            "(target_steps の segment_frames) がありません. README の「次に"
            "すること」の 1 で, 区間を刻みに分けてデータセットを書き出して"
            "ください"
        )
    frames = inputs.get("target_segments") or {}
    if frames.get("step") is None or frames.get("seconds") is None:
        raise ValueError(
            "ML-EDA が区間の正解の刻みの秒とそろえた秒 (model_inputs の "
            "target_segments) を返しません. ML-EDA を新しいバージョンに"
            "してください"
        )

    # テンプレートの約束は音声の入力を名前を問わない 1 つとするので, 特徴の抽出が
    # 注意のマスクも返すモデルはまだ使えない
    if MASK_INPUT in INPUT_NAMES:
        raise ValueError(
            "データセットの入力に, 音声の特徴の他に注意のマスク "
            f"({MASK_INPUT}) があります. 今のテンプレートは音声の入力を 1 つだけ"
            "受けるので, 特徴の抽出が注意のマスクを返す学習済みのモデルはまだ"
            "使えません. データの分析の段階で, 注意のマスクを返さない学習済みの"
            "モデル (facebook/wav2vec2-base など) を選んでください"
        )
    state = {
        "width": width,
        "classes": [str(name) for name in inputs.get("classes") or []],
        "seconds": float(frames["seconds"]),
        "source_step": float(frames["step"]),
    }

    # 学習しない相手は, 学習用で半分以上の刻みで立つクラスごとに, 音声の
    # 全体をそのクラスの区間にするモデル (区間は重なってよい). そのような
    # クラスが無ければ, 区間を出さないモデル
    share = y_train.double().mean(dim=(0, 1))
    labels = [name for name, value in zip(state["classes"], share.tolist())
              if value >= 0.5]
    state["answer_labels"] = labels
    state["answer"] = [{"start": 0.0, "end": state["seconds"], "label": name}
                       for name in labels]

    # 分割ごとの, そろえた秒までの正解の区間の秒. 区間の誤り率は正解の
    # 区間の秒で割るので, 判定に使う分割が 0 秒なら学習の前に止める.
    # 判定に使わない分割が 0 秒なら, 注意だけにしてその分割の比は出さない
    judged = verdict_split(dataset)
    totals = {
        split: sum(segment_seconds(count_target(dataset, split,
                                                state)).values())
        for split in SEGMENT_SPLITS if split in dataset.frames
    }
    if totals.get(judged, 0.0) <= 0.0:
        raise ValueError(
            f"判定に使う{SEGMENT_SPLITS[judged]}の分割に, 音声をそろえた "
            f"{state['seconds']:g} 秒までの正解の区間が 1 秒もありません. "
            "区間の誤り率は正解の区間の秒で割るので数えられません. データの"
            "分析の段階で, 分け方 (検証用とテスト用の割合か乱数の種) を"
            "変えて区間のある音声がこの分割に入るようにするか, 区間が"
            "そろえた秒より後ろにしか無いなら音声をそろえる秒を長くして, "
            "データセットを書き出し直してください"
        )
    state["empty"] = [split for split, total in totals.items()
                      if total <= 0.0]

    # そろえた秒より後ろにかかる区間の数 (その秒までで学び, 数える)
    state["outside"] = {
        split: sum(float(item["end"]) > state["seconds"]
                   for segments in split_segments(dataset, split)
                   for item in segments)
        for split in SEGMENT_SPLITS if split in dataset.frames
    }

    return state


def split_segments(dataset: Dataset, split: str) -> list[list[dict]]:
    """
    分割の表の区間の列を, 件ごとの区間の並びにする関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (分割の表と目的変数の列)
    split: str
        分割の名前

    Returns
    ----------
    segments: list[list[dict]]
        件ごとの, start, end (秒), label を持つ区間の並び (読み込みが音声の
        長さで切った秒のまま)
    """
    column = dataset.frames[split][dataset.target]
    segments = [loads(value) for value in column]

    return segments


def count_target(dataset: Dataset, split: str, state: dict) -> list:
    """
    判定の表とテスト用の評価で数える正解の区間を返す関数

    学習の正解 (刻みにした tensor) ではなく, 分割の表の区間の秒で数える.
    刻みの細かさで値が変わらないようにするため

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    state: dict
        target_state の値 (そろえた秒)

    Returns
    ----------
    target: list
        件ごとの区間の並び. 0 秒からそろえた秒までに切る (モデルはそろえた
        秒より後ろの音声を見ないため. ML-EDA が刻みにするときと同じ切り方)
    """
    seconds = state["seconds"]
    target = [
        [{"start": max(float(item["start"]), 0.0),
          "end": min(float(item["end"]), seconds),
          "label": str(item["label"])}
         for item in segments
         if min(float(item["end"]), seconds) > max(float(item["start"]), 0.0)]
        for segments in split_segments(dataset, split)
    ]

    return target


def train_target(y: torch.Tensor, state: dict) -> tuple:
    """
    正解を, 学習の loss に渡す形にする関数

    モデルの刻みは 1 バッチの確認まで分からないので, 正解の刻みのまま
    渡し, batch_values でモデルの刻みに合わせる

    Parameters
    ----------
    y: torch.Tensor
        正解 (件数, 正解の刻みの数, クラスの数) の 0 と 1
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    targets: tuple
        正解の刻みのままの 1 つ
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
        (件数, 刻みの数, クラスの数) の logits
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
        (件数, 刻みの数, クラスの数) の logits
    """
    output = feed(model, x)

    return output


def frame_weights(count: int, steps: int, state: dict) -> torch.Tensor:
    """
    正解の刻みとモデルの刻みが重なる秒を求める関数

    Parameters
    ----------
    count: int
        正解の刻みの数
    steps: int
        モデルの出力の刻みの数
    state: dict
        target_state の値 (そろえた秒と正解の刻みの秒)

    Returns
    ----------
    weights: torch.Tensor
        (正解の刻みの数, モデルの刻みの数) の, 2 つの刻みが重なる秒
        (float64). 正解の刻みは 0 秒からそろえた秒までに切る (ML-EDA は
        そろえた秒より後ろを区間に数えないため)
    """
    # 刻みの境目は番号 × 刻みの秒. モデルの 1 刻みはそろえた秒 / 刻みの数
    seconds = state["seconds"]
    source = (torch.arange(count + 1, dtype=torch.float64)
              * state["source_step"]).clamp(max=seconds)
    model_edges = (torch.arange(steps + 1, dtype=torch.float64)
                   * (seconds / steps))
    low = torch.maximum(source[:-1, None], model_edges[None, :-1])
    high = torch.minimum(source[1:, None], model_edges[None, 1:])
    weights = (high - low).clamp(min=0.0)

    return weights


def model_frames(y: torch.Tensor, steps: int, state: dict) -> torch.Tensor:
    """
    正解の刻みごとのクラスを, モデルの刻みごとのクラスにする関数

    ML-EDA と同じく, モデルの刻みの時間の半分以上がクラスの立つ正解の
    刻みに入れば 1 にする

    Parameters
    ----------
    y: torch.Tensor
        (件数, 正解の刻みの数, クラスの数) の 0 と 1
    steps: int
        モデルの出力の刻みの数
    state: dict
        target_state の値

    Returns
    ----------
    target: torch.Tensor
        (件数, モデルの刻みの数, クラスの数) の float32 の 0 と 1 (y と
        同じ機器)
    """
    # クラスが立つ正解の刻みと重なる秒を, モデルの刻みごとに足す. 行列は
    # 刻みの数と機器ごとに 1 度だけ作る
    key = (int(y.shape[1]), int(steps), float(state["seconds"]),
           float(state["source_step"]), str(y.device))
    weights = FRAME_WEIGHTS.get(key)
    if weights is None:
        weights = frame_weights(y.shape[1], steps, state).to(
            device=y.device, dtype=torch.float32
        )
        FRAME_WEIGHTS[key] = weights
    covered = torch.einsum("bfc,ft->btc", y.float(), weights)
    half = state["seconds"] / steps / 2
    target = (covered >= half - HALF_TOLERANCE).float()

    return target


def batch_values(output: torch.Tensor, targets: tuple, state: dict) -> dict:
    """
    1 バッチ分の loss を求める関数

    区間は重なってよいので, クラスごとの二値の交差エントロピーにする

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (件数, 刻みの数, クラスの数)
    targets: tuple
        正解の刻みのままの 0 と 1 の 1 つ
    state: dict
        target_state の値

    Returns
    ----------
    outputs: dict
        モデルの刻みに合わせた正解との, 二値の交差エントロピー (loss)
    """
    logits = output.float()
    target = model_frames(targets[0], logits.shape[1], state)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
    outputs = {"loss": loss}

    return outputs


def decode(output: torch.Tensor, state: dict) -> list[list[dict]]:
    """
    モデルの出力を, 件ごとの区間の並びにする関数

    推論パッケージと同じ戻し方 (ML-Inference の segments_from_logits) で,
    境目と除く秒は 1 バッチの確認で決めた値

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (件数, 刻みの数, クラスの数)
    state: dict
        target_state の値と, 1 バッチの確認で足した値 (1 刻みの秒, 境目,
        除く秒)

    Returns
    ----------
    prediction: list[list[dict]]
        件ごとの, start, end, label, score を持つ区間の並び
    """
    prediction = [
        segments_from_logits(row, state["classes"], state["step"],
                             state["threshold"], state["min_seconds"])
        for row in output.float().cpu()
    ]

    return prediction


def join_predictions(parts: list, state: dict) -> list[list[dict]]:
    """
    バッチごとの予測を, 分割の予測につなぐ関数

    Parameters
    ----------
    parts: list
        バッチごとの, 件ごとの区間の並び
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    prediction: list[list[dict]]
        件の順につないだ区間の並び
    """
    prediction = [item for part in parts for item in part]

    return prediction


def item_values(
    prediction: list, target: list, metric: str, state: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    1 件ごとの, 誤った秒と正解の区間の秒を求める関数

    Parameters
    ----------
    prediction: list
        件ごとの予測の区間の並び
    target: list
        件ごとの正解の区間の並び (count_target)
    metric: str
        指標 (segment_error)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    values: tuple[np.ndarray, np.ndarray]
        (件数, 1) の分子と分母. クラスごとに予測と正解が食い違う秒の和と,
        正解の区間の秒の和 (ML-Inference の segment_error)
    """
    errors, totals = segment_error(list(prediction), list(target))
    values = (errors.reshape(-1, 1), totals.reshape(-1, 1))

    return values


def metric_value(
    numerators: np.ndarray, denominators: np.ndarray, metric: str
) -> float:
    """
    誤った秒の和を, 正解の区間の秒の和で割る関数

    Parameters
    ----------
    numerators: np.ndarray
        1 件ごとの誤った秒
    denominators: np.ndarray
        1 件ごとの正解の区間の秒
    metric: str
        指標 (segment_error)

    Returns
    ----------
    value: float
        区間の誤り率

    Raises
    ----------
    ValueError
        正解の区間が 1 つも無い場合
    """
    total = float(np.sum(denominators))
    if total == 0:
        raise ValueError(
            "正解の区間が 1 つも無いので, 区間の誤り率を数えられません"
        )
    value = float(np.sum(numerators)) / total

    return value


def rivals(state: dict) -> list[dict]:
    """
    選んだ指標で比べる, 学習しない相手を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (学習しない相手の答えとそのラベル)

    Returns
    ----------
    found: list[dict]
        相手の 1 つ (名前, 呼べるもの, 答えのラベル, 比べる正解の列).
        学習用で半分以上の刻みで立つクラスごとに音声の全体をそのクラスの
        区間にするモデルか, そのようなクラスが無ければ区間を出さないモデル
    """
    labels = list(state["answer_labels"])
    name = ("常に区間を出さないモデル" if not labels
            else "常に音声の全体を"
            + "と".join(f"「{label}」" for label in labels)
            + "の区間にするモデル")
    found = [{"name": name, "caller": ConstantCaller(state["answer"]),
              "answer": "、".join(labels) or None, "column": None}]

    return found


def row_extras(prediction: list, target: list, state: dict) -> dict:
    """
    判定の表の指標のある行に添える値を求める関数

    Parameters
    ----------
    prediction: list
        予測の区間 (使わない)
    target: list
        正解の区間 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    extras: dict
        空 (時間の区間には添える値が無い)
    """
    extras: dict = {}

    return extras


def reference_metrics(state: dict) -> list[dict]:
    """
    判定の表とテスト用の評価に参考として足す指標を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    found: list[dict]
        空 (時間の区間には参考の指標が無い)
    """
    found: list[dict] = []

    return found


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list
) -> list[dict]:
    """
    判定の表の, 指標の無い行 (誤った秒で件ごとに比べた行) を作る関数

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
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        学習しない相手と足した相手ごとに, 誤った秒がモデルのほうが短い件
        (better_rows) と長い件 (worse_rows) の数の 1 行
    """
    # 指標のある行と同じ数え方の, 1 件ごとの誤った秒
    errors, _ = count_items(caller, dataset, split, "segment_error", state)
    rows = []
    found = [*((item, "constant", item["answer"]) for item in rivals(state)),
             *((item, item["kind"], None) for item in added)]
    for item, kind, answer in found:
        rival, _ = count_items(item["caller"], dataset, split,
                               "segment_error", state)
        rows.append({
            "rows": int(errors.shape[0]),
            "better_rows": int((errors[:, 0] < rival[:, 0]).sum()),
            "worse_rows": int((errors[:, 0] > rival[:, 0]).sum()),
            "trivial_answer": answer, "trivial_name": item["name"],
            "trivial_kind": kind,
        })

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    クラスごとに正解と予測の区間の秒を比べた表 (evaluations/
    segment_errors_<分割>.json. 1 行が 1 つのクラス) を書く関数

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
    # 件が無ければ書かずに終了
    truth = count_target(dataset, split, state)
    if not truth:
        return
    predicted = caller.predictions(dataset, split)

    # クラスごとに, 区間の誤り率と同じ数え方で食い違う秒を求め, 重なる秒
    # から見逃しと余分に分ける
    rows = []
    for label in state["classes"]:
        mine = [[item for item in segments if item["label"] == label]
                for segments in predicted]
        real = [[item for item in segments if item["label"] == label]
                for segments in truth]
        errors, totals = segment_error(mine, real)
        target = float(totals.sum())
        guessed = float(segment_seconds(mine, [label])[label])
        shared = (target + guessed - float(errors.sum())) / 2
        rows.append({
            "label": label, "target_seconds": round(target, 6),
            "predicted_seconds": round(guessed, 6),
            "missed_seconds": round(max(target - shared, 0.0), 6),
            "extra_seconds": round(max(guessed - shared, 0.0), 6),
            "error_rate": (float(errors.sum()) / target if target > 0
                           else None),
        })
    save_evaluation(
        experiment, f"segment_errors_{split}", rows, split,
        better={"error_rate": "lower"},
        description=f"{TRIVIAL_SPLITS[split]}の分割で、クラスごとに正解の"
        "区間と予測の区間の秒を比べた表。target_seconds は正解の区間の秒、"
        "predicted_seconds はモデルが出した区間の秒、missed_seconds は正解"
        "にあるのにモデルが出さなかった秒 (見逃し)、extra_seconds は正解に"
        "無いのにモデルが出した秒 (余分)、error_rate は見逃しと余分の秒の和"
        "を正解の区間の秒で割った値 (正解の区間の無いクラスは null)。1 行"
        "が 1 つのクラスです。"
    )


def segment_settings(cfg: Any) -> tuple[Any, Any]:
    """
    config の, 区間に戻す境目と除く秒を返す関数

    Parameters
    ----------
    cfg: Any
        config (output.threshold と output.min_seconds)

    Returns
    ----------
    settings: tuple[Any, Any]
        境目と除く秒 (書いていなければ ML-Inference の既定)
    """
    output = cfg.get("output") if hasattr(cfg, "get") else None
    threshold = output.get("threshold") if hasattr(output, "get") else None
    seconds = output.get("min_seconds") if hasattr(output, "get") else None
    settings = (DEFAULT_THRESHOLD if threshold is None else threshold,
                DEFAULT_MIN_SECONDS if seconds is None else seconds)

    return settings


def check_output(
    output: torch.Tensor, x: torch.Tensor, spec: Path, cfg: Any,
    state: dict
) -> tuple[Optional[str], dict]:
    """
    1 バッチの確認で, 出力の形を確かめ, 1 刻みの秒と区間に戻す設定を
    決める関数

    Parameters
    ----------
    output: torch.Tensor
        1 バッチの predict の出力
    x: torch.Tensor
        そのバッチの入力 (使わない)
    spec: Path
        プロジェクトのモデルの定義 (使わない)
    cfg: Any
        config (区間に戻す境目と除く秒)
    state: dict
        target_state の値 (クラスの数とそろえた秒)

    Returns
    ----------
    found: tuple[Optional[str], dict]
        合わなければ何をどう直すかの文 (合えば None) と, state に足す値
        (1 刻みの秒 step, 境目 threshold, 除く秒 min_seconds と, そろえた
        秒より後ろにかかる区間があれば train.log に書く注意の文 note)
    """
    # 1 件の出力は (刻みの数, クラスの数) の並び
    shape, width = tuple(output.shape), state["width"]
    if len(shape) != 3 or shape[-1] != width or shape[1] == 0:
        problem = (f"モデルの出力の形 {list(shape)} が, (件数, 刻みの数, "
                   f"クラスの数 {width}) と合いません. README の「次にする"
                   "こと」の 2 で, 出力を刻みごとのクラスの logits にして"
                   "ください")
        return problem, {}

    # 1 刻みの秒は, そろえた秒を出力の刻みの数で割った値 (整数の標本の数で
    # 割り切れるとは限らない). 境目と除く秒は config (無ければ既定)
    step = state["seconds"] / shape[1]
    threshold, min_seconds = segment_settings(cfg)
    errors = check_segment_settings(state["classes"], step, threshold,
                                    min_seconds, prefix="config の output.")
    if errors:
        return "".join(errors), {}
    found: dict = {"step": step, "threshold": float(threshold),
                   "min_seconds": float(min_seconds)}

    # そろえた秒より後ろにかかる区間は, その秒までで学び, 数える. 推論も
    # そろえた秒までしか見ない
    notes = []
    counts = [f"{SEGMENT_SPLITS[split]}に {count} 個"
              for split, count in state["outside"].items() if count]
    if counts:
        notes.append(
            f"音声をそろえた {state['seconds']:g} 秒より後ろにかかる区間が"
            f"{', '.join(counts)}あります. その区間は {state['seconds']:g} "
            "秒までを学び, 数えます (後ろの音声は切ったので使いません. 推論"
            "でも音声の先頭からそろえた秒までしか見ないので, 後ろの区間は"
            "出ません)"
        )

    # 判定に使わない分割で正解の区間が無ければ, その分割の比は出さない
    for split in state["empty"]:
        notes.append(
            f"{SEGMENT_SPLITS[split]}の分割に, 音声をそろえた "
            f"{state['seconds']:g} 秒までの正解の区間が 1 秒もありません. "
            "この分割の区間の誤り率は出しません"
        )
    if notes:
        found["note"] = ". ".join(notes)

    return None, found


def bundle_options(state: dict) -> dict:
    """
    推論パッケージを作るときの, 出力の形と区間に戻す設定を返す関数

    Parameters
    ----------
    state: dict
        target_state の値と, 1 バッチの確認で足した値

    Returns
    ----------
    options: dict
        ML-Inference の make_bundle の form と output_options (クラスの
        名前, 1 刻みの秒, 境目, 除く秒. 学習のスクリプトが区間に戻すのと
        同じ値)
    """
    options = {
        "form": FORM,
        "output_options": {
            "classes": list(state["classes"]), "step": state["step"],
            "threshold": state["threshold"],
            "min_seconds": state["min_seconds"],
        },
    }

    return options
'''

# 出力の部品: 雑音の除去. 出力は入力と同じ形の波形, 正解は入力にそろえた
# 雑音の無い波形
DENOISE_CODE = '''

# 出力の部品: 雑音の除去 (出力は入力と同じ形の波形. 正解はレシピの
# align_audio が入力と同じ形にそろえた, 雑音の無い正解の波形)

# 推論パッケージの出力の形 (ML-Inference の FORM_NAMES)
FORM = $form

# 正解の音声を入力にそろえた正解の種類 (ML-EDA の model_inputs の
# target_kind)
AUDIO_KIND = "audio"

# 学習しない相手の名前 (判定の文の呼び方と同じ)
INPUT_RIVAL = "入力をそのまま返すモデル"

# 判定の表の指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、SI-SDR がモデルのほうが高い件の数 (better_rows) と"
    "低い件の数 (worse_rows) です。"
)


class InputCaller:
    def predictions(self, dataset: Dataset, split: str) -> torch.Tensor:
        """
        分割の入力の波形をそのまま返す関数

        雑音を除かない, 学習しない相手 (入力をそのまま返すモデル) の予測

        Parameters
        ----------
        dataset: Dataset
            ML-EDA のデータセット
        split: str
            分割の名前

        Returns
        ----------
        prediction: torch.Tensor
            (件数, チャンネルの数, 標本の数) の入力の波形
        """
        x, _ = dataset.tensors(split)
        prediction = x.float()

        return prediction


def output_width(dataset: Dataset, inputs: dict) -> int:
    """
    モデルの出力の大きさ (チャンネルの数) を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    inputs: dict
        ML-EDA の model_inputs の値

    Returns
    ----------
    width: int
        正解の音声のチャンネルの数 (分からなければ 0. 正解の手順が無い
        データセットは target_state が止める)
    """
    width = int(inputs.get("outputs") or 0)

    return width


def target_state(
    dataset: Dataset, y_train: torch.Tensor, width: int
) -> dict:
    """
    データセットの正解の音声と学習用の分割の正解から, 部品が使う値を
    求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (書き出した場所)
    y_train: torch.Tensor
        学習用の分割の正解 (件数, チャンネルの数, 標本の数) の波形
    width: int
        モデルの出力の大きさ (チャンネルの数)

    Returns
    ----------
    state: dict
        チャンネルの数 (width) と, 1 件の標本の数 (samples)

    Raises
    ----------
    ValueError
        レシピに正解の音声を入力にそろえる手順が無い場合と, 正解の形が
        (件数, チャンネルの数, 標本の数) でない場合
    """
    # 正解の音声を入力と同じ形にした正解 (ML-EDA の model_inputs が,
    # 書き出しと同じ値をレシピの当てはめた値から返す)
    inputs = model_inputs(dataset.path)
    if inputs.get("target_kind") != AUDIO_KIND:
        raise ValueError(
            "データセットのレシピに, 正解の音声を入力にそろえる正解の手順 "
            "(target_steps の align_audio) がありません. README の「次に"
            "すること」の 1 で, 正解の音声を入力にそろえてデータセットを"
            "書き出してください"
        )
    if y_train.dim() != 3 or int(y_train.shape[1]) != width:
        raise ValueError(
            f"正解の形 {list(y_train.shape)} が, (件数, チャンネルの数 "
            f"{width}, 標本の数) と合いません. ML-EDA を新しいバージョンに"
            "して, データセットを書き出し直してください"
        )
    state = {"width": width, "samples": int(y_train.shape[2])}

    return state


def train_target(y: torch.Tensor, state: dict) -> tuple:
    """
    正解を, 学習の loss に渡す形にする関数

    Parameters
    ----------
    y: torch.Tensor
        正解 (件数, チャンネルの数, 標本の数) の波形
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    targets: tuple
        float32 の波形の 1 つ
    """
    targets = (y.float(),)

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
        データセットの配列のバッチ (雑音の入った波形)
    targets: tuple
        train_target の正解 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    output: torch.Tensor
        (件数, チャンネルの数, 標本の数) の波形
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
        データセットの配列のバッチ (雑音の入った波形)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    output: torch.Tensor
        (件数, チャンネルの数, 標本の数) の波形
    """
    output = feed(model, x)

    return output


def batch_values(output: torch.Tensor, targets: tuple, state: dict) -> dict:
    """
    1 バッチ分の loss と SI-SDR を求める関数

    loss は正解の波形との差の絶対値の平均 (L1). SI-SDR は件の平均で,
    判定の表とテスト用の評価と同じ ML-Inference の si_sdr で数える

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (件数, チャンネルの数, 標本の数)
    targets: tuple
        正解の波形の 1 つ
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    outputs: dict
        L1 の loss と, 件の平均の SI-SDR (si_sdr)
    """
    estimate = output.float()
    target = targets[0].float()
    loss = nn.L1Loss()(estimate, target)
    values = si_sdr(estimate.detach().cpu().numpy(), target.cpu().numpy())
    outputs = {"loss": loss, "si_sdr": float(np.mean(values))}

    return outputs


def decode(output: torch.Tensor, state: dict) -> torch.Tensor:
    """
    モデルの出力を, CPU の波形にする関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (件数, チャンネルの数, 標本の数)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    prediction: torch.Tensor
        CPU の float32 の波形
    """
    prediction = output.float().cpu()

    return prediction


def join_predictions(parts: list, state: dict) -> torch.Tensor:
    """
    バッチごとの予測を, 分割の予測につなぐ関数

    Parameters
    ----------
    parts: list
        バッチごとの波形
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    prediction: torch.Tensor
        件の順につないだ波形
    """
    prediction = torch.cat(parts)

    return prediction


def item_values(
    prediction: torch.Tensor, target: torch.Tensor, metric: str, state: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    1 件ごとの SI-SDR を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        件ごとの予測の波形
    target: torch.Tensor
        件ごとの正解の波形
    metric: str
        指標 (si_sdr)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    values: tuple[np.ndarray, np.ndarray]
        (件数, 1) の分子 (ML-Inference の si_sdr. dB) と, 全て 1 の分母
    """
    scores = si_sdr(prediction.float().numpy(), target.float().numpy())
    numerators = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    values = (numerators, np.ones_like(numerators))

    return values


def metric_value(
    numerators: np.ndarray, denominators: np.ndarray, metric: str
) -> float:
    """
    1 件ごとの SI-SDR を, 件で平均する関数

    Parameters
    ----------
    numerators: np.ndarray
        1 件ごとの SI-SDR
    denominators: np.ndarray
        1 件ごとの分母 (全て 1)
    metric: str
        指標 (si_sdr)

    Returns
    ----------
    value: float
        件の平均の SI-SDR

    Raises
    ----------
    ValueError
        件が 1 つも無い場合
    """
    total = float(np.sum(denominators))
    if total == 0:
        raise ValueError("件が 1 つも無いので, SI-SDR を数えられません")
    value = float(np.sum(numerators)) / total

    return value


def rivals(state: dict) -> list[dict]:
    """
    選んだ指標で比べる, 学習しない相手を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    found: list[dict]
        相手の 1 つ (名前, 呼べるもの, 答え, 比べる正解の列). 入力の波形を
        そのまま返すモデル (雑音を除かないときの SI-SDR)
    """
    found = [{"name": INPUT_RIVAL, "caller": InputCaller(), "answer": None,
              "column": None}]

    return found


def row_extras(
    prediction: torch.Tensor, target: torch.Tensor, state: dict
) -> dict:
    """
    判定の表の指標のある行に添える値を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        予測の波形 (使わない)
    target: torch.Tensor
        正解の波形 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    extras: dict
        空 (雑音の除去には添える値が無い)
    """
    extras: dict = {}

    return extras


def reference_metrics(state: dict) -> list[dict]:
    """
    判定の表とテスト用の評価に参考として足す指標を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    found: list[dict]
        空 (雑音の除去には参考の指標が無い)
    """
    found: list[dict] = []

    return found


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list
) -> list[dict]:
    """
    判定の表の, 指標の無い行 (SI-SDR で件ごとに比べた行) を作る関数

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
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        学習しない相手と足した相手ごとに, SI-SDR がモデルのほうが高い件
        (better_rows) と低い件 (worse_rows) の数の 1 行
    """
    # 指標のある行と同じ数え方の, 1 件ごとの SI-SDR
    scores, _ = count_items(caller, dataset, split, "si_sdr", state)
    rows = []
    found = [*((item, "constant", item["answer"]) for item in rivals(state)),
             *((item, item["kind"], None) for item in added)]
    for item, kind, answer in found:
        rival, _ = count_items(item["caller"], dataset, split, "si_sdr",
                               state)
        rows.append({
            "rows": int(scores.shape[0]),
            "better_rows": int((scores[:, 0] > rival[:, 0]).sum()),
            "worse_rows": int((scores[:, 0] < rival[:, 0]).sum()),
            "trivial_answer": answer, "trivial_name": item["name"],
            "trivial_kind": kind,
        })

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    追加の評価の表を書く関数

    雑音の除去には追加の表が無いので, 何も書かない

    Parameters
    ----------
    experiment: Experiment
        実験 (使わない)
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    split: str
        評価する分割 (使わない)
    caller: Any
        モデルを呼ぶもの (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    None
    """


def check_output(
    output: torch.Tensor, x: torch.Tensor, spec: Path, cfg: Any,
    state: dict
) -> tuple[Optional[str], dict]:
    """
    1 バッチの確認で, 出力が入力と同じ形の波形かを確かめる関数

    Parameters
    ----------
    output: torch.Tensor
        1 バッチの predict の出力
    x: torch.Tensor
        そのバッチの入力 (雑音の入った波形)
    spec: Path
        プロジェクトのモデルの定義 (使わない)
    cfg: Any
        config (使わない)
    state: dict
        target_state の値 (チャンネルの数と 1 件の標本の数)

    Returns
    ----------
    found: tuple[Optional[str], dict]
        合わなければ何をどう直すかの文 (合えば None) と, state に足す値
        (足す値は無いので空)
    """
    # 入力と正解は同じ形 (ML-EDA の align_audio が入力にそろえる)
    expected = [int(x.shape[0]), state["width"], state["samples"]]
    if list(x.shape) != expected:
        problem = (f"データセットの入力の形 {list(x.shape)} が, 正解の形 "
                   f"{expected} と合いません. README の「次にすること」の "
                   "1 で, 正解の音声を入力にそろえてデータセットを書き出し"
                   "直してください")
        return problem, {}

    # 1 件の出力は入力と同じ (チャンネルの数, 標本の数) の波形
    shape = list(output.shape) if isinstance(output, torch.Tensor) else None
    if shape != expected:
        problem = (f"モデルの出力の形 {shape} が, 入力と同じ (件数, "
                   f"チャンネルの数 {state['width']}, 標本の数 "
                   f"{state['samples']}) と合いません. README の「次に"
                   "すること」の 2 で, 出力を入力と同じ形の波形にして"
                   "ください")
        return problem, {}

    return None, {}


def bundle_options(state: dict) -> dict:
    """
    推論パッケージを作るときの, 出力の形を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    options: dict
        ML-Inference の make_bundle の form (音声. 標本化の周波数と長さは
        推論パッケージがデータセットのレシピから読む)
    """
    options = {"form": FORM}

    return options
'''

# 作り方の部品: 一から学ぶ
ARRAY_CODE = '''

# 出力の部品: 数値の配列 (出力は正解と同じ形の配列. 学習はチャンネルごとに
# 標準化した値で行い, 元の単位で測る. 数える単位は 1 件)$complex_note

# 推論パッケージの出力の形 (ML-Inference の FORM_NAMES)
FORM = $form

# 正解の配列をそろえた正解の種類 (ML-EDA の model_inputs の target_kind)
ARRAY_KIND = "array"

# このスクリプトを書き出したときの, 入力と正解の値の種類
WRITTEN_KINDS = $written_kinds

# 学習の loss (config の output.loss) と, 書いていないときの既定
LOSSES = {"mse": nn.MSELoss(), "l1": nn.L1Loss()}
DEFAULT_LOSS = $loss

# 学習で記録する元の単位の誤差の名前 (mae は絶対誤差, mse は二乗誤差)
RECORDED = $recorded

# 参考の指標 (判定には使わない) の名前と画面の名前
RELATIVE_METRIC = "relative_l2"
RELATIVE_NAME = $relative_name

# 学習しない相手の名前 (判定の文は, この名前のまま相手を呼ぶ)
MEAN_RIVAL = "位置ごとの平均を返すモデル"
FLAT_RIVAL = "全ての位置で同じ平均を返すモデル"
INPUT_RIVAL = "${input_name}返すモデル"
LINEAR_RIVAL = "${given_name}を線形に補間するモデル"

# 線形の補間の呼び方 (空間の軸の数から. 4 つ以上の軸は補間の相手を置かない)
LINEAR_MODES = {1: "linear", 2: "bilinear", 3: "trilinear"}

# 読み込みが付ける, 入力の配列の場所の列 (1 件ごとの誤差の表の件の名前)
PATH_COLUMN = "path"

# 判定の表の指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、モデルの誤差が相手より小さい件の数 (better_rows) と"
    "大きい件の数 (worse_rows) です。"
)

# 入力を返す相手の誤差を 0 とみなす幅 (配列の最も大きい値に対する割合.
# 標準化した入力を元の単位に戻すと, float32 の丸めの分だけずれるため)
ROUNDING = 2 * float(np.finfo(np.float32).eps)

# 学習しない相手でも当てられるチャンネルを, 判定に使わない理由の文 ({same} は原因の文)
NEEDLESS = "{same}なので、予測する必要がなく、判定には使っていません。"


class InputCaller:
    def __init__(self, scale: Optional[dict], size: Optional[list] = None):
        # 入力の標準化の値 (標準化していなければ None) と, 補間する先の
        # 空間の大きさ (そのまま返すなら None)
        self.scale = scale
        self.size = size

    def predictions(self, dataset: Dataset, split: str) -> torch.Tensor:
        """
        分割の入力の配列を, 元の単位に戻して返す関数

        入力をそのまま返すか, 空間の大きさだけを正解に合わせて線形に補間
        する, 学習しない相手の予測

        Parameters
        ----------
        dataset: Dataset
            ML-EDA のデータセット
        split: str
            分割の名前

        Returns
        ----------
        prediction: torch.Tensor
            (件数, チャンネルの数, 空間...) の元の単位の入力 (size があれば
            正解の空間の大きさ)
        """
        x, _ = dataset.tensors(split)
        prediction = $read_input
        if self.scale is not None:
            prediction = original_unit(
                prediction, torch.tensor(self.scale["center"]),
                torch.tensor(self.scale["scale"])
            )
        if self.size is not None:
$resize

        return prediction


def channel_values(values: torch.Tensor, array: torch.Tensor) -> torch.Tensor:
    """
    チャンネルごとの値を, 配列のチャンネルの軸に掛かる形にする関数

    Parameters
    ----------
    values: torch.Tensor
        チャンネルごとの値 (チャンネルの数,)
    array: torch.Tensor
        (件数, チャンネルの数, 空間...) の配列

    Returns
    ----------
    placed: torch.Tensor
        (1, チャンネルの数, 1...) の float32 の値 (array と同じ機器)
    """
    placed = values.to(array.device, torch.float32).reshape(
        1, -1, *[1] * (array.dim() - 2)
    )

    return placed


def original_unit(
    array: torch.Tensor, center: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """
    チャンネルごとに標準化した配列を, 元の単位に戻す関数

    Parameters
    ----------
    array: torch.Tensor
        標準化した配列 (件数, チャンネルの数, 空間...)
    center: torch.Tensor
        チャンネルごとの平均
    scale: torch.Tensor
        チャンネルごとの標準偏差

    Returns
    ----------
    restored: torch.Tensor
        元の単位の配列
    """
    restored = array * channel_values(scale, array) + (
        channel_values(center, array)
    )

    return restored


def check_kinds(inputs: dict, y_train: torch.Tensor) -> None:
    """
    入力と正解が実数か複素数かが, 書き出したときと同じかを確かめる関数

    違うまま学習すると, 虚部を捨てた値で最後まで進む

    Parameters
    ----------
    inputs: dict
        ML-EDA の model_inputs の値
    y_train: torch.Tensor
        学習用の分割の正解

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        書き出した後に, 入力か正解の実数と複素数が替わった場合
    """
    given = str(inputs["inputs"][0]["dtype"]).startswith("complex")
    found = {"入力": "複素数" if given else "実数",
             "正解": "複素数" if y_train.is_complex() else "実数"}
    changed = "、".join(
        f"{name}は{kind}ではなく{found[name]}"
        for name, kind in WRITTEN_KINDS.items() if found[name] != kind
    )
    if changed:
        raise ValueError(
            "学習のコードを書き出したときと、値の種類が違います。データセットの"
            f"{changed}です。このまま学習すると、正しい結果になりません。問題の"
            "設定に今のデータを入れて、学習のコードを書き出し直してください。モデ"
            "ルも、新しい README のとおりに作り直してください。"
        )


def output_width(dataset: Dataset, inputs: dict) -> int:
    """
    モデルの出力の大きさ (チャンネルの数) を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    inputs: dict
        ML-EDA の model_inputs の値

    Returns
    ----------
    width: int
        正解の配列のチャンネルの数 (分からなければ 0. 正解の配列の無い
        データセットは target_state が止める)
    """
    width = int(inputs.get("outputs") or 0)

    return width


def target_state(
    dataset: Dataset, y_train: torch.Tensor, width: int
) -> dict:
    """
    データセットの正解の配列と学習用の分割の正解から, 部品が使う値を求める
    関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (書き出した場所)
    y_train: torch.Tensor
        学習用の分割の正解 (件数, チャンネルの数, 空間...) の元の単位の配列
    width: int
        モデルの出力の大きさ (チャンネルの数)

    Returns
    ----------
    state: dict
        チャンネルの数 (width), 1 件の正解の形 (target_shape) と入力の形
        (input_shape), チャンネルの名前 (channels), チャンネルごとに判定
        するか (apart), 学習用の正解のチャンネルごとの平均 (center) と
        標準偏差 (scale), 学習用の位置ごとの平均 (average), 入力の標準化の
        値 (input_scale. 標準化していなければ None)

    Raises
    ----------
    ValueError
        レシピに正解の配列をそろえる手順が無い場合と, 正解の形がデータ
        セットの説明と違う場合と, 書き出した後に値の種類が替わった場合
    """
    # 正解の配列の形と名前 (ML-EDA が, 書き出しと同じ値を返す)
    inputs = model_inputs(dataset.path)
    if inputs.get("target_kind") != ARRAY_KIND:
        raise ValueError(
            "データセットのレシピに, 正解の配列をそろえる正解の手順 "
            "(target_steps の align_array) がありません. README の「次に"
            "すること」の 1 で, 正解の配列を選んでデータセットを書き出して"
            "ください"
        )
    shape = [int(size) for size in inputs["target_shape"]]
    if list(y_train.shape[1:]) != shape or shape[0] != width:
        raise ValueError(
            f"1 件の正解の形 {list(y_train.shape[1:])} が, データセットの"
            f"説明の形 {shape} と合いません. ML-EDA を新しいバージョンに"
            "して, データセットを書き出し直してください"
        )
    check_kinds(inputs, y_train)

$scale_lines
    names = [str(name)
             for name in dataset.info["arrays"]["target"]["channels"]]
    state = {
        "width": width, "target_shape": shape,
        "input_shape": [int(size)
                        for size in inputs["inputs"][0]["shape"][1:]],
        "channels": names, "apart": by_channels(names),
        "center": $center,
        "scale": torch.where(scale > 0, scale, torch.ones_like(scale)),
        "average": $average,
        "input_scale": inputs.get("input_scale"),
    }

    return state


def column_names(dataset: Dataset, count: int) -> list[str]:
    """
    判定の表の列の名前 (チャンネルの名前) を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    count: int
        列の数

    Returns
    ----------
    names: list[str]
        チャンネルごとに数えたならチャンネルの名前の順. 全てのチャンネルを
        まとめて 1 つに数えたなら「全てのチャンネル」
    """
    names = [str(name)
             for name in dataset.info["arrays"]["target"]["channels"]]
    if len(names) != count:
        names = ["全てのチャンネル"]

    return names


def train_target(y: torch.Tensor, state: dict) -> tuple:
    """
    正解を, 学習の loss に渡す形にする関数

    Parameters
    ----------
    y: torch.Tensor
        元の単位の正解 (件数, チャンネルの数, 空間...)
    state: dict
        target_state の値

    Returns
    ----------
    targets: tuple
        学習用の平均と標準偏差でチャンネルごとに標準化した配列の 1 つ
    """
    y = $read_target
    targets = ((y - channel_values(state["center"], y))
               / channel_values(state["scale"], y),)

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
        モデルの出力 (標準化した配列)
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
        モデルの出力 (標準化した配列)
    """
    output = feed(model, x)

    return output


def batch_values(output: torch.Tensor, targets: tuple, state: dict) -> dict:
    """
    1 バッチ分の loss と記録する指標を求める関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (標準化した配列)
    targets: tuple
        標準化した正解の 1 つ
    state: dict
        target_state の値と, 1 バッチの確認で決めた loss

    Returns
    ----------
    outputs: dict
        標準化した値の loss と, 元の単位の誤差 (RECORDED の名前. 全ての
        チャンネルをまとめた値なので, 単位の違うチャンネルがあれば数の
        大きいチャンネルで決まる. ベストモデルは loss で選ぶ)
    """
    # チャンネルを同じ重みで学び, 元の単位に直した誤差を記録
$error_lines
    value = error.abs().mean() if RECORDED == "mae" else (
        error.pow(2).mean()
    )
    outputs = {"loss": loss, RECORDED: value}

    return outputs


def decode(output: torch.Tensor, state: dict) -> torch.Tensor:
    """
    モデルの出力を, 元の単位の配列にする関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (標準化した配列)
    state: dict
        target_state の値

    Returns
    ----------
    prediction: torch.Tensor
        チャンネルごとの標準化を戻した, CPU の $kind の配列
    """
    prediction = original_unit($read_output, state["center"],
                               state["scale"]).cpu()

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

    推論の段階と同じ ML-Inference の array_errors で数える (学習と推論の
    値を合わせるため)

    Parameters
    ----------
    prediction: torch.Tensor
        元の単位の予測 (件数, チャンネルの数, 空間...)
    target: torch.Tensor
        元の単位の正解 (prediction と同じ形)
    metric: str
        指標 (rmse, mae か, 参考の relative_l2)
    state: dict
        target_state の値

    Returns
    ----------
    values: tuple[np.ndarray, np.ndarray]
        1 件ごとの分子 (rmse は位置ごとの二乗誤差の平均, 他は指標の値) と
        分母 (1. 相対 L2 誤差は, 正解が全て 0 で求められない件だけ 0). 列は
        チャンネルごと. 相対 L2 誤差と, チャンネルが 1 つか 9 つ以上の配列は
        全てのチャンネルをまとめた 1 列
    """
    # 件が無ければ空 (数える関数が止まるため)
    apart = state["apart"] and metric != RELATIVE_METRIC
    if target.shape[0] == 0:
        empty = np.zeros((0, state["width"] if apart else 1))
        return empty, empty

    # RMSE は件の平均の後で平方根にするので, 1 件ごとには二乗誤差の平均
    found = array_errors(prediction, target, by_channel=apart)[metric]
    if metric == "rmse":
        found = found ** 2
    found = found.reshape(target.shape[0], -1)
    known = np.isfinite(found)
    values = (np.where(known, found, 0.0), known.astype(np.float64))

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
        1 件ごとの分母
    metric: str
        指標 (rmse, mae か, 参考の relative_l2)

    Returns
    ----------
    value: float
        件の平均 (RMSE は二乗誤差の平均の平方根)

    Raises
    ----------
    ValueError
        数えられる件が 1 つも無い場合
    """
    total = float(np.sum(denominators))
    if total == 0:
        raise ValueError("数えられる件が 1 つもありません")
    mean = float(np.sum(numerators)) / total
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
        相手の名前 (name), 呼べるもの (caller), 比べる列 (column. 全て),
        1 件ごとの誤差の表の列の名前 (key), この相手の誤差が 0 のときに
        正解について言えること (same) の並び. 学習用の位置ごとの平均を返す
        モデルと, 位置が 2 つ以上なら, 全ての位置でチャンネルごとの平均を
        返すモデル (位置で平均が変わらない場では, 位置ごとの平均に学習用の
        件の雑音が乗って弱くなるため), 入力と正解の形が同じなら入力を
        そのまま返すモデル, チャンネルの数が同じで空間の大きさだけが違う
        なら入力を線形に補間するモデル
    """
    average = state["average"]
    found = [{"name": MEAN_RIVAL, "caller": ConstantCaller(average),
              "column": None, "key": "mean_rmse", "same": "全ての件で同じ値"}]
    given, target = state["input_shape"], state["target_shape"]
    if average[0].numel() > 1:
        flat = $flat
        found.append({"name": FLAT_RIVAL,
                      "caller": ConstantCaller(flat.expand_as(average)),
                      "column": None, "key": "flat_rmse",
                      "same": "全ての件で同じ値"})
    if given == target:
        found.append({"name": INPUT_RIVAL,
                      "caller": InputCaller(state["input_scale"]),
                      "column": None, "key": "$input_key",
                      "same": "${given_name}と同じ値"})
    elif given[0] == target[0] and len(given) == len(target) and (
        len(target) - 1 in LINEAR_MODES
    ):
        found.append({"name": LINEAR_RIVAL,
                      "caller": InputCaller(state["input_scale"],
                                            target[1:]),
                      "column": None, "key": "$linear_key",
                      "same": "${given_name}を線形に補間した値と同じ"})

    return found


def needless_channels(dataset: Dataset, split: str, state: dict) -> dict:
    """
    学習しない相手が全ての件で当てる, 予測する必要の無いチャンネルを探す
    関数

    全ての件で同じ値や, 入力と同じ値のチャンネルでは, 学習しない相手の
    誤差が 0 になり, どれだけ良いモデルでも負ける. 他のチャンネルの良し
    悪しが分かるように, 判定には使わない

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        判定に使う分割 (test か valid)
    state: dict
        target_state の値

    Returns
    ----------
    found: dict
        チャンネルの名前から, 判定に使わない理由の文. チャンネルごとに
        判定しない配列と, 全てのチャンネルがそうなる配列では空 (判定する
        チャンネルを残すため)
    """
    _, target = dataset.tensors(split)
    if not state["apart"] or len(target) == 0:
        return {}

    # 相手ごとの, 全ての件で誤差が 0 のチャンネル (入力を返す相手だけ,
    # float32 の丸めの分は 0 とみなす)
    largest = np.array([float(target[:, index].abs().max())
                        for index in range(state["width"])])
    largest = np.maximum(largest, state["center"].abs().numpy())
    found: dict = {}
    for item in rivals(state):
        share = ROUNDING if isinstance(item["caller"], InputCaller) else 0.0
        errors = array_errors(item["caller"].predictions(dataset, split),
                              target, by_channel=True)["rmse"]
        same = (errors <= share * largest).all(axis=0)
        for index in np.flatnonzero(same):
            found.setdefault(state["channels"][index],
                             NEEDLESS.format(same=item["same"]))
    if len(found) == state["width"]:
        found = {}

    return found


def marked_rows(
    rows: list, dataset: Dataset, split: str, state: dict
) -> tuple[list[dict], str]:
    """
    判定の表の, 予測する必要の無いチャンネルの行に理由を書く関数

    Parameters
    ----------
    rows: list
        判定の表の行 (plain_rows と骨の metric_rows)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        判定に使う分割 (test か valid)
    state: dict
        target_state の値

    Returns
    ----------
    found: tuple[list[dict], str]
        理由 (reason) を書いた行を持つ表 (判定の文は, 理由のある行を使わず
        に理由を伝える) と, 表の説明に足す文 (該当するチャンネルが無ければ
        表のままと空の文)
    """
    needless = needless_channels(dataset, split, state)
    marked = [{**row, "reason": needless[row["column"]]}
              if row.get("column") in needless else row for row in rows]
    note = "".join(f"{name} は、{reason}" for name, reason in needless.items())

    return marked, note


def log_test(
    experiment: Experiment, numerators: np.ndarray, denominators: np.ndarray,
    state: dict
) -> None:
    """
    テスト用の分割の, 問題の設定で選んだ指標の値を train.log に書く関数

    Parameters
    ----------
    experiment: Experiment
        実験
    numerators: np.ndarray
        1 件ごとの分子 (列は item_values と同じ)
    denominators: np.ndarray
        1 件ごとの分母
    state: dict
        target_state の値

    Returns
    ----------
    None
    """
    # 単位の違うチャンネルを 1 つの値に混ぜないように, チャンネルごとに書く
    # (9 つ以上は 1 件ごとの誤差もまとめて数えるので, まとめた値と書く)
    names = [""]
    if state["apart"]:
        names = [f" ({name})" for name in state["channels"]]
    elif state["width"] > 1:
        names = [" (全てのチャンネルをまとめた値)"]
    for index, name in enumerate(names):
        value = metric_value(numerators[:, index], denominators[:, index],
                             TRIVIAL_METRIC)
        experiment.logger.info(
            f"テスト用の{TEST_NAME}{name}: {value:,.6g}"
        )


def row_extras(
    prediction: torch.Tensor, target: torch.Tensor, state: dict
) -> dict:
    """
    判定の表の指標のある行に添える値を返す関数

    Parameters
    ----------
    prediction: torch.Tensor
        モデルの予測 (使わない)
    target: torch.Tensor
        正解 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    extras: dict
        数えた単位 unit (item は 1 件. 隣どうしの位置は似ているので, 位置
        ごとに数えると差を確かに見せすぎる)
    """
    extras = {"unit": "item"}

    return extras


def reference_metrics(state: dict) -> list[dict]:
    """
    判定の表とテスト用の評価に参考として足す指標を返す関数

    Parameters
    ----------
    state: dict
        target_state の値

    Returns
    ----------
    found: list[dict]
        相対 L2 誤差の 1 つ. 0 から大きく離れた値のチャンネルがあれば,
        小さく見えることの注意 (ML-Inference の relative_l2_note) を説明に
        足す
    """
    scale = {"center": state["center"].tolist(),
             "scale": state["scale"].tolist()}
    note = (f"{RELATIVE_NAME}の行は参考で、判定には使いません。"
            + (relative_l2_note(scale, state["channels"]) or ""))
    found = [{"metric": RELATIVE_METRIC, "name": RELATIVE_NAME,
              "note": note}]

    return found


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list
) -> list[dict]:
    """
    判定の表の, 指標の無い行 (件の少ない分割の判定に使う行) を作る関数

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
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        相手ごとに, モデルの誤差 (問題の設定で選んだ指標) が小さい件
        (better_rows) と大きい件 (worse_rows) の数の 1 行. チャンネルごとに
        判定するなら, チャンネルと相手の組ごとの 1 行で, column に
        チャンネルの名前を書く. 相手は誤差の小さい順に並べる (全ての件で
        勝つなど, 件の数が同じ相手が並ぶと, 判定は先の行を最も手強い相手
        と呼ぶため)
    """
    # 指標のある行と同じ数え方の, 1 件ごとの誤差
    model, _ = count_items(caller, dataset, split, TRIVIAL_METRIC, state)
    found = [(item, kind,
              count_items(item["caller"], dataset, split, TRIVIAL_METRIC,
                          state)[0])
             for item, kind in [*((item, "constant")
                                  for item in rivals(state)),
                                *((item, item["kind"]) for item in added)]]
    rows = []
    for index, name in enumerate(column_names(dataset, model.shape[1])):
        place = {"column": name} if state["apart"] else {}
        order = np.argsort([float(rival[:, index].sum())
                            for _, _, rival in found], kind="stable")
        for item, kind, rival in [found[number] for number in order]:
            rows.append({
                "rows": int(model.shape[0]),
                "better_rows": int((model[:, index]
                                    < rival[:, index]).sum()),
                "worse_rows": int((model[:, index]
                                   > rival[:, index]).sum()),
                "trivial_answer": None, "trivial_name": item["name"],
                "trivial_kind": kind, **place, "unit": "item",
            })

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    1 件ごとの誤差の表 (evaluations/items_<分割>.csv. 1 行が 1 件で, 大きく
    外した順) を書く関数

    並びは RMSE の大きい順. チャンネルごとに判定する配列では, 単位の大きい
    チャンネルだけで順が決まらないように, チャンネルごとに学習用の標準偏差
    で割った RMSE (scaled_rmse. 予測する必要の無いチャンネルは入れない) の
    大きい順にし, チャンネルごとの RMSE の列 (rmse:<チャンネル>) も書く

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
    # 件が無ければ書かずに終了 (誤差を求められないため)
    _, target = dataset.tensors(split)
    if len(target) == 0:
        return

    # 件の名前 (入力の配列の場所) と, モデルと相手の 1 件ごとの誤差
    frame = dataset.frames[split]
    names = (list(frame[PATH_COLUMN].astype(str))
             if PATH_COLUMN in frame.columns
             else [f"{number + 1} 件目" for number in range(len(target))])
    prediction = caller.predictions(dataset, split)
    errors = array_errors(prediction, target)
    columns = {"rmse": errors["rmse"], "mae": errors["mae"],
               RELATIVE_METRIC: errors[RELATIVE_METRIC]}
    for item in rivals(state):
        rival = item["caller"].predictions(dataset, split)
        columns[item["key"]] = array_errors(rival, target)["rmse"]

    # チャンネルごとの RMSE と, 並べる値
    ordered = errors["rmse"]
    if state["apart"]:
        found = array_errors(prediction, target, by_channel=True)["rmse"]
        needless = needless_channels(dataset, split, state)
        kept = [index for index, name in enumerate(state["channels"])
                if name not in needless]
        scaled = found[:, kept] / state["scale"].numpy()[kept]
        ordered = np.sqrt((scaled ** 2).mean(axis=1))
        columns = {"scaled_rmse": ordered, **columns,
                   **{f"rmse:{name}": found[:, index]
                      for index, name in enumerate(state["channels"])}}

    # 並べる値の大きい順 (求められない相対 L2 誤差は空の欄)
    path = Path(experiment.run_dir) / "evaluations" / f"items_{split}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        rows = writer(file)
        rows.writerow(["file_name", *columns])
        for index in np.argsort(-ordered, kind="stable"):
            rows.writerow([names[index], *(
                float(values[index]) if np.isfinite(values[index]) else ""
                for values in columns.values()
            )])


def check_output(
    output: torch.Tensor, x: torch.Tensor, spec: Path, cfg: Any,
    state: dict
) -> tuple[Optional[str], dict]:
    """
    1 バッチの確認で, 出力が正解と同じ形の配列かを確かめ, 学習の loss を
    決める関数

    Parameters
    ----------
    output: torch.Tensor
        1 バッチの predict の出力
    x: torch.Tensor
        そのバッチの入力 (件数だけを使う)
    spec: Path
        プロジェクトのモデルの定義 (使わない)
    cfg: Any
        config (output.loss)
    state: dict
        target_state の値 (1 件の正解の形)

    Returns
    ----------
    found: tuple[Optional[str], dict]
        合わなければ何をどう直すかの文 (合えば None) と, state に足す値
        (学習の loss の名前)
    """
$check_kind    # 1 件の出力は正解と同じ形 (違えば, どの軸が違うかを伝える)
    expected = (int(x.shape[0]), *state["target_shape"])
    shape = tuple(output.shape) if isinstance(output, torch.Tensor) else ()
    if shape != expected:
        gap = shape_gap(shape, expected, "正解", counted=True)
        problem = (f"モデルの出力の形 {list(shape)} が, 正解の形 "
                   f"{list(expected)} と合いません ({gap}). README の「次に"
                   "すること」の 2 で, 出力を正解と同じ形の配列にして"
                   "ください")
        return problem, {}

    # 学習の loss (config に無ければ, 問題の設定で選んだ指標に合うもの)
    section = cfg.get("output") if hasattr(cfg, "get") else None
    chosen = section.get("loss") if hasattr(section, "get") else None
    loss = DEFAULT_LOSS if chosen is None else str(chosen)
    if loss not in LOSSES:
        problem = (f"config の output.loss ({loss}) は {' か '.join(LOSSES)} "
                   f"にしてください. 空なら {DEFAULT_LOSS} です")
        return problem, {}

    return None, {"loss": loss}


def bundle_options(state: dict) -> dict:
    """
    推論パッケージを作るときの, 出力の形と標準化の値を返す関数

    Parameters
    ----------
    state: dict
        target_state の値

    Returns
    ----------
    options: dict
        ML-Inference の make_bundle の form と target_scale (チャンネル
        ごとの平均と標準偏差. チャンネルの名前と軸と 1 件の形は推論
        パッケージがデータセットから読む)
    """
    options = {"form": FORM,
               "target_scale": {"center": state["center"].tolist(),
                                "scale": state["scale"].tolist()}}

    return options
'''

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

# 作り方の部品: 学習済みの重みを元に学ぶ. 今のテンプレートの作り方の関数 (skeleton.py の
# BASED_STEP) に続けて書く, 決まった口と微調整の前のモデルを数える関数
BASED_PORTS = '''

# 作り方の部品: 学習済みの重みを元に学ぶ (今のテンプレートと同じ関数で学習する範囲を
# 決め, 微調整の前のモデルを比べる相手にする部品)

def check_method(spec: Path, path: Path, cfg: Any) -> Optional[str]:
    """
    出力先を作る前に, 学習済みの重みを読むノードがあるかと, データセットの
    学習済みのモデルの手順が定義と合うかを確かめる関数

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
        止める文 (合えば None. バージョンを比べられないときの文は今のテンプレートの
        METHOD_NOTES に足して, 止めない)
    """
    # 学習済みの重みを読むノード (無ければ作り方に合わない)
    based = based_nodes(spec)
    if not based:
        problem: Optional[str] = (
            f"{spec} に学習済みの重みを読むノードがありません. 作り方が"
            f"「{METHOD_LABEL}」なので, 学習済みの重みを使わないなら, 問題の"
            "設定の段階で作り方を「一から学習」に変えてください. 使うなら, "
            "モデルの作成・選定の段階で学習済みの重みを読むノードを定義に置いて"
            "ください"
        )
        return problem

    # データセットの学習済みのモデルの手順と, 入力に線でつながるノードの比べ
    # (今のテンプレートと同じ関数)
    problem = recipe_problems(spec, path, based)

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
        組み立てて学習済みの重みを読んだモデル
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
    # 出力先を作る前に見つけた文と, transformers のバージョンの違い
    for note in [*METHOD_NOTES, *version_notes(dataset)]:
        experiment.logger.warning(note)

    # 頭だけ学習したモデルを比べる相手にするための, 作り方を当てる前の写し
    # (一部か全体を微調整するときだけ)
    untouched = deepcopy(model) if HEAD_RIVAL else None

    # 作り方に合わせて学習するパラメータを決める (当たらない名前があるか,
    # 学習するものが無ければ, 数える前に止まる)
    based = based_nodes(spec)
    x, y = (values[:2] for values in dataset.tensors("train"))
    result = set_trainable(
        model, based, list(cfg.model.get("trainable") or []),
        run=lambda: forward(model, x, train_target(y, state), state)
    )
    if result["unmatched"]:
        print("config の model.trainable の名前に当たるパラメータがありま"
              "せん: " + ", ".join(result["unmatched"]))
        raise SystemExit(1)
    if result["idle"]:
        print(IDLE.format(names=", ".join(result["opened"] or based)))
        raise SystemExit(1)
    for note in result["notes"]:
        experiment.logger.warning(note)
    if not result["trainable"]:
        print("学習するパラメータがありません. 頭だけ学習するなら, 学習済みの重み"
              "を読むノードの後ろに頭 (nn.Linear など) を置いてください")
        raise SystemExit(1)
    experiment.logger.info(
        f"作り方: {METHOD_LABEL}. 学習済みの重みを読むノード: "
        f"{', '.join(based)}. 学習するパラメータ {result['trainable']:,} 個, "
        f"止めたパラメータ {result['frozen']:,} 個"
        + (f". 学習する所: {', '.join(result['opened'])}"
           if result["opened"] else "")
    )

    # 学習を始める前に, 微調整の前のモデルと, 本体を止めて頭だけ学習した
    # モデルを数える
    added = before_rival(model, spec, based, cfg, experiment, dataset, state)
    added += head_added(untouched, spec, based, cfg, experiment, dataset,
                        state)

    return added


def head_added(
    model: Optional[nn.Module], spec: Path, based: list[str], cfg: Any,
    experiment: Experiment, dataset: Dataset, state: dict
) -> list[dict]:
    """
    同じ定義で本体を止めて頭だけを学習したモデルを, 判定の表と同じ分割で
    骨の数える入口で数え, 比べる相手にする関数

    Parameters
    ----------
    model: Optional[nn.Module]
        組み立てて, 作り方を当てる前に写したモデル (頭だけ学習する作り方
        なら None)
    spec: Path
        実験にコピーしたモデルの定義
    based: list[str]
        学習済みの重みを読むノードの名前
    cfg: Any
        config
    experiment: Experiment
        実験 (train.log に書く. 学習して数える機器)
    dataset: Dataset
        ML-EDA のデータセット
    state: dict
        出力の部品の target_state の値

    Returns
    ----------
    added: list[dict]
        相手 (name, caller, column, kind) の 1 つ. caller は判定に使う
        分割の予測を控えた SavedCaller, kind は判定の表の trivial_kind の
        値. 相手にしなければ空
    """
    # 学習は骨の Step と同じ loss で, 正解は骨が loss に渡す形
    added: list[dict] = []
    head = head_rival(model, spec, based, Step(state), cfg, experiment,
                      train_tensors(dataset, "train", state),
                      train_tensors(dataset, "valid", state))
    if head is None:
        return added

    # 判定に使う分割の予測だけを控えて渡す (ModelCaller を持ち越さない)
    caller = ModelCaller(head[1], state, experiment.device,
                         cfg.data.batch_size)
    saved = SavedCaller(caller, dataset, verdict_split(dataset))
    added = [{"name": head[0], "caller": saved, "column": None,
              "kind": "head"}]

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
        学習済みの重みを読み, 学習を始める前のモデル
    spec: Path
        実験にコピーしたモデルの定義
    based: list[str]
        学習済みの重みを読むノードの名前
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
        相手 (name, caller, column, kind) の 1 つ. caller は判定に使う
        分割の予測を控えた SavedCaller, kind は判定の表の trivial_kind の
        値. 相手にしなければ空
    """
    # 相手にしない場合は理由を 1 行
    added: list[dict] = []
    reason = rival_reason(model, spec, based, dataset, state)
    if reason is not None:
        experiment.logger.info(
            f"微調整の前の学習済みのモデルとは比べません: {reason}"
        )
        return added

    # 学習の前に, 判定に使う分割の予測だけを控えて渡す (ModelCaller は
    # 分割ごとの予測を控えるので持ち越さない)
    caller = ModelCaller(model, state, experiment.device,
                         cfg.data.batch_size)
    saved = SavedCaller(caller, dataset, verdict_split(dataset))
    names = weights_names(spec, based)
    added = [{"name": f"微調整の前の学習済みのモデル ({names})",
              "caller": saved, "column": None, "kind": "before"}]
    experiment.logger.info(
        f"微調整の前の学習済みのモデル ({names}) を比べる相手にします"
    )

    return added


def rival_reason(
    model: nn.Module, spec: Path, based: list[str], dataset: Dataset,
    state: dict
) -> Optional[str]:
    """
    微調整の前のモデルを相手にしない理由を返す関数

    微調整の前の出力が正解と対応しない次の 3 つの場合に理由を返す. 学習済みの
    重みを読むノードの外にパラメータがある (新しい頭を置いた分類など),
    読むときに作り直した層がある, クラスのある課題で学習済みのモデルのラベルと
    クラスの対応が取れない

    Parameters
    ----------
    model: nn.Module
        学習済みの重みを読んだモデル
    spec: Path
        実験にコピーしたモデルの定義
    based: list[str]
        学習済みの重みを読むノードの名前
    dataset: Dataset
        ML-EDA のデータセット (クラスの名前)
    state: dict
        出力の部品の target_state の値 (クラスの名前 classes があれば,
        データセットのクラスより先に使う. 時間の区間は区間のラベル)

    Returns
    ----------
    reason: Optional[str]
        相手にしない理由 (相手にするなら None)
    """
    # 学習済みの重みを読むノードの外のパラメータ (ノードの名前で示す)
    inside = tuple(f"nodes.{name}." for name in based)
    outside = list(dict.fromkeys(
        key.split(".")[1] if key.startswith("nodes.") else key
        for key, _ in model.named_parameters() if not key.startswith(inside)
    ))
    if outside:
        reason: Optional[str] = (
            f"学習済みの重みを読むノード ({', '.join(based)}) の外にパラメータを"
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
        reason = (f"学習済みの重みを読むときに作り直したパラメータがあり "
                  f"({', '.join(rebuilt)}), 微調整の前の出力が正解と対応"
                  "しないため")
        return reason

    # 学習済みのモデルのラベルとクラスの, 名前と順の比べ. クラスは出力の部品の
    # state のもの (時間の区間の区間のラベルはデータセットのクラスに無い)
    reason = None
    classes = [
        str(int(value)) if isinstance(value, float) and value.is_integer()
        else str(value)
        for value in state.get("classes") or dataset.info.get("classes") or []
    ]
    if not classes:
        return reason
    labels = model_labels(model, nodes, based)
    if labels is None:
        reason = ("学習済みのモデルのラベル (id2label) が分からず, データセットの"
                  "クラスとの対応が取れないため")
    elif labels != classes:
        reason = (f"学習済みのモデルのラベル {labels} が, データセットのクラス "
                  f"{classes} と同じ順で同じでなく, 対応が取れないため")

    return reason


def rebuilt_counts(
    model: nn.Module, nodes: dict, based: list[str]
) -> list[tuple[str, Optional[int], Optional[int], Optional[str]]]:
    """
    学習済みの重みを読むノードごとに, 読むときに作り直したパラメータの数を返す
    関数

    外部の重みは ML-ModelControl の読み込みの報告 (weights_report の new と
    mismatched) で, transformers の部品は手元の重みのファイルの見出しと
    組み立てたモデルの比べで数える. どちらでもない部品 (tv.Model と
    timm.Model の引数で読む重みなど) は分からないとする

    Parameters
    ----------
    model: nn.Module
        学習済みの重みを読んだモデル
    nodes: dict
        定義のノード
    based: list[str]
        学習済みの重みを読むノードの名前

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
    transformers の部品が読んだ重みのファイルを, 手元から探す関数
    (ネットワークは使わない)

    ノードのバージョンの safetensors を先に探し, 無ければ pytorch_model.bin
    を探す. ML-ModelControl が変換の PR の safetensors で読み直した部品は,
    読んだファイルを部品が持つので, この関数の前にそちらを使う
    (header_counts)

    Parameters
    ----------
    params: dict
        ノードの引数 (model_name, revision)

    Returns
    ----------
    files: Optional[list[Path]]
        保存したディレクトリか, 組み立てで手元に置いた Hugging Face の
        キャッシュの model.safetensors か pytorch_model.bin (分けて保存
        したものは目次が指す全てのファイル). 見つからなければ None
    """
    name = str(params["model_name"])
    revision = str(params.get("revision") or "main")
    local = Path(name).expanduser()

    # 1 つのファイルか, 分けて保存したときの目次
    for file in (
        "model.safetensors", "model.safetensors.index.json",
        "pytorch_model.bin", "pytorch_model.bin.index.json"
    ):
        if local.is_dir():
            found: Optional[Path] = local / file
        else:
            found = cached_file(name, file, revision)
        if found is None or not found.is_file():
            continue
        if not file.endswith(".index.json"):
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
    重みのファイルから, 重みのキーと形を返す関数 (重みの値は読まない)

    safetensors は見出しだけを読む. pytorch_model.bin は mmap で開き, 値を
    メモリに読まずに形だけを取る (mmap で開けない古い形のファイルは読めない
    とする)

    Parameters
    ----------
    files: list[Path]
        safetensors か pytorch_model.bin のファイル

    Returns
    ----------
    shapes: Optional[dict]
        重みのキーから形の並びへの辞書. 読めないファイルがあれば None
    """
    found: dict = {}
    for file in files:
        # pytorch_model.bin は重みの辞書を mmap で開く. 読めない理由は
        # torch のバージョンとファイルの形で様々なので, どの例外でも読めない
        # とする
        if file.suffix == ".bin":
            try:
                weights = torch.load(file, map_location="cpu",
                                     weights_only=True, mmap=True)
                found.update({key: list(value.shape)
                              for key, value in weights.items()})
            except Exception:
                shapes: Optional[dict] = None
                return shapes
            continue

        # 先頭の 8 バイトが見出しの長さ, 続く JSON が見出し
        try:
            with open(file, "rb") as stream:
                size = int.from_bytes(stream.read(8), "little")
                header = loads(stream.read(size))
        except (OSError, ValueError):
            shapes = None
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
    # 手元の重みのファイルのキーと形. 変換の PR の safetensors で読み直した
    # 部品 (ML-ModelControl の weights_file) は, 読んだファイルそのものを
    # 見る
    converted = getattr(module, "weights_file", None)
    files = [Path(converted)] if converted else weights_files(params)
    shapes = header_shapes(files) if files else None
    if shapes is None:
        counts: tuple[Optional[int], Optional[int], Optional[str]] = (
            None, None, "手元に重みのファイルが無いか読めない"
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

    # 足りないキー (共有の相手が読めたものと, 保存しない決まりのキーを
    # 除く) と形の違うキー. 保存しない決まりのキー (Marian の位置の埋め込み
    # など) は, 読むたびに同じ値を作り直すので重みのファイルに無い
    loaded = {state[key].data_ptr() for key in state if key in found}
    unsaved = set(getattr(inner, "_keys_to_ignore_on_save", None) or ())
    missing = [key for key in state
               if key not in found and key not in unsaved
               and state[key].data_ptr() not in loaded]
    mismatched = [key for key in state if found.get(key) is not None
                  and list(state[key].shape) != found[key]]
    counts = (len(missing), len(mismatched))

    return counts


def model_labels(
    model: nn.Module, nodes: dict, based: list[str]
) -> Optional[list[str]]:
    """
    学習済みの重みを読む分類のノードの, 出力の番号の順のラベルを返す関数

    Parameters
    ----------
    model: nn.Module
        学習済みの重みを読んだモデル
    nodes: dict
        定義のノード
    based: list[str]
        学習済みの重みを読むノードの名前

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

'''


def class_code(problem: dict, stages: dict) -> str:
    """
    出力の部品「クラス」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (陽性クラス)
    stages: dict
        受け渡し (推論の意思決定から確率の境目)

    Returns
    ----------
    code: str
        部品の決まった口を定めるコード
    """
    threshold = outcome_threshold(stages["inference"]["decision"])
    code = positive_code(problem) + Template(CLASS_CODE).substitute(
        form=literal(ASSEMBLY_OUTPUTS["クラス"]["form"]),
        positive=literal(positive_text(problem)),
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


# 出力の部品「文」の, 誤った単語を数えるコード (TEXT_CODE の後ろに続ける.
# numpy だけを使うので, テストはこの文だけを動かして確かめる)
WORD_CODE = '''

# WER を参考に足す, 空白を含む正解の文の割合の下限
SPACED_SHARE = 0.5


def spaced_texts(texts: list) -> bool:
    """
    正解の文が空白で単語に区切られているかを決める関数

    学習用の分割の正解の文で決める. 言語の名前はレシピに無いことがあり,
    文そのものを見れば言語によらず同じ決め方ができるため. テスト用の正解
    で決めないのは, 判定に使う分割を見て数える指標を変えないため. 空白で
    区切る言語でも 1 語の文は空白を含まないので, 空白を含む文が 1 つでも
    あれば区切るとはしない. 空でない文のうち, 前後を除いて空白を含む文が
    SPACED_SHARE 以上なら区切るとする (日本語の文に英語の語が混じって
    空白が入る程度では区切らない)

    Parameters
    ----------
    texts: list
        学習用の分割の正解の文

    Returns
    ----------
    spaced: bool
        空白で単語に区切られていれば真 (空でない文が無ければ偽)
    """
    filled = [text.strip() for text in texts if text.strip()]
    if not filled:
        return False
    # 数えるのは半角の空白だけ (全角の空白で文節を区切った日本語の文を,
    # 単語に区切った文と取り違えないため)
    count = sum(" " in text for text in filled)
    spaced = count >= SPACED_SHARE * len(filled)

    return spaced


def word_errors(predictions: list, targets: list) -> tuple:
    """
    1 件ごとの, 誤った単語の数と正解の単語の数を求める関数

    単語は空白で区切ったもの. 大文字と小文字や句読点はそろえない
    (ML-Inference の text_errors が文字を数えるときと同じ). WER は比の
    指標なので, CER と同じく件ごとの分子と分母を返す

    Parameters
    ----------
    predictions: list
        予測した文の並び
    targets: list
        正解の文の並び (予測と同じ件数)

    Returns
    ----------
    values: tuple
        (件数,) の誤った単語の数 (挿入, 削除, 置き換えの最も少ない数) と
        正解の単語の数 (どちらも float64)

    Raises
    ----------
    ValueError
        予測と正解の件数が違う場合
    """
    if len(predictions) != len(targets):
        raise ValueError(
            f"予測の文 ({len(predictions)} 件) と正解の文 ({len(targets)} 件)"
            " の件数が違います"
        )
    errors, lengths = [], []
    for prediction, target in zip(predictions, targets):
        # 1 行ずつ更新する動的計画法 (単語の並びの Levenshtein 距離)
        guess, truth = prediction.split(), target.split()
        previous = list(range(len(truth) + 1))
        for i, word in enumerate(guess, 1):
            current = [i]
            for j, other in enumerate(truth, 1):
                current.append(min(previous[j] + 1, current[j - 1] + 1,
                                   previous[j - 1] + (word != other)))
            previous = current
        errors.append(previous[-1])
        lengths.append(len(truth))
    values = (np.array(errors, dtype=np.float64),
              np.array(lengths, dtype=np.float64))

    return values
'''


def text_code(problem: dict, stages: dict) -> str:
    """
    出力の部品「文」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (使わない)
    stages: dict
        受け渡し (使わない)

    Returns
    ----------
    code: str
        部品の決まった口を定めるコード (誤った単語を数える WORD_CODE を
        後ろに続ける)
    """
    code = Template(TEXT_CODE).substitute(
        form=literal(ASSEMBLY_OUTPUTS["文"]["form"]),
        word_name=literal(METRIC_NAMES["wer"]),
        ctc_unit=literal(TEXT_DECODINGS["ctc"]["unit"])
    ) + WORD_CODE

    return code


def scratch_code(problem: dict, output: str) -> str:
    """
    作り方の部品「一から学ぶ」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (作り方)
    output: str
        出力の部品の識別子 (使わない. 作り方の部品の口をそろえるため)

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


# 作り方が一部か全体の微調整のとき, 本体を止めて頭だけ学習したモデルを
# 比べる相手にする出力の部品の識別子. 学習済みの本体の後ろに新しい頭を置く
# 部品 (クラスと時間の区間) で, 文は学習済みのモデルをそのまま微調整するので
# 作らない
HEAD_RIVAL_OUTPUTS = ("class", "segments")


def based_code(problem: dict, output: str) -> str:
    """
    作り方の部品「学習済みの重みを元に学ぶ」の, 学習のスクリプトに書くコードを
    作る関数

    学習する範囲を決める関数は今のテンプレート (skeleton.py の BASED_STEP) と同じ
    ものを書き, 決まった口と微調整の前のモデルを数える関数を続ける. 頭だけ
    学習したモデルは, 学習済みの本体の後ろに新しい頭を置く出力の部品
    (HEAD_RIVAL_OUTPUTS) で, 作り方が一部か全体の微調整のときだけ作る

    Parameters
    ----------
    problem: dict
        問題の設定 (作り方)
    output: str
        出力の部品の識別子 (ASSEMBLY_OUTPUTS の id)

    Returns
    ----------
    code: str
        部品の決まった口を定めるコード
    """
    method = active_value(problem, f"{PART}.method")
    rival = method != "head" and output in HEAD_RIVAL_OUTPUTS
    code = based_step(method, rival) + BASED_PORTS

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


def text_size(stages: dict) -> str:
    """
    出力の部品「文」の, README の出力の大きさの文を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (使わない. 語彙の数はデータセットで決まる)

    Returns
    ----------
    text: str
        出力の大きさの文
    """
    text = ("位置ごとの語彙の数 (正解の文を番号にした tokenizer の語彙の数. "
            "その tokenizer と同じ学習済みのモデルをそのまま置けば合う)")

    return text


def segments_code(problem: dict, stages: dict) -> str:
    """
    出力の部品「時間の区間」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (使わない)
    stages: dict
        受け渡し (使わない)

    Returns
    ----------
    code: str
        部品の決まった口と数える正解の口を定めるコード
    """
    code = Template(SEGMENTS_CODE).substitute(
        form=literal(ASSEMBLY_OUTPUTS["時間の区間"]["form"])
    )

    return code


def segments_size(stages: dict) -> str:
    """
    出力の部品「時間の区間」の, README の出力の大きさの文を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (使わない. クラスはデータセットで決まる)

    Returns
    ----------
    text: str
        出力の大きさの文
    """
    text = ("刻みごとのクラスの数 (sigmoid を付けない値. クラスはデータ"
            "セットの区間のラベル)")

    return text


def segments_data_lines(stages: dict) -> list[str]:
    """
    出力の部品「時間の区間」の, README の「次にすること」の 1 のレシピの
    値の行を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (区間の列と作り方の部品)

    Returns
    ----------
    lines: list[str]
        字下げした箇条の行 (区間の列, タスク, 正解の手順, 長さをそろえる
        1 件ごとの前処理)
    """
    based = stages["assembly"]["method_part"] == "based"
    lines = [
        f"    - 目的変数 (区間の列): `{stages['data']['target']}`, タスク: "
        "`none`. 区間の列は, 音声のフォルダの区間の表 `segments.csv` (列 "
        "`file_name`, `start`, `end`, `label`. 秒) から読み込みが作る",
        ("    - 正解の手順 (`target_steps`): `segment_frames` で区間を"
         "刻みごとのクラスにする (刻みの秒は `step`). 刻みはモデルの出力の"
         "刻みと違ってよい. train.py がモデルの刻みに合わせて学び, 判定は"
         "区間の秒で数える"),
        ("    - 1 件ごとの前処理 (`item_steps`): 音声を先頭から決まった秒に"
         "そろえる (区間は先頭から数えるため). "
         + (f"`pretrained_feature_extractor` に `seconds` を書き, 頭を置く"
            "学習済みのモデルと同じ特徴の抽出にする (例 `[{op: resample, rate: "
            "16000}, {op: mix_channels, channels: 1}, {op: "
            "pretrained_feature_extractor, model: facebook/wav2vec2-base, "
            f"seconds: {SEGMENT_SECONDS}}}]`)" if based
            else "`fix_length` の `align` は `start` にする")
         + ". そろえた秒より後ろの区間は, 学習にも評価にも使わない. 推論"
         "でも音声の先頭からそろえた秒までしか見ないので, 後ろの区間は"
         "出ない"),
    ]

    return lines


def segments_model_text(stages: dict) -> str:
    """
    出力の部品「時間の区間」の, README の「次にすること」の 2 の初めの文を
    作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (勧める同梱の例)

    Returns
    ----------
    text: str
        入力と出力の決まり (勧める例があれば例の名前と形も)
    """
    example = stages["model"]["example"]
    text = ("入力をデータセットの入力 (音声. 名前は問わない) にし, 出力を"
            "刻みごとのクラスの logits (件数 × 刻みの数 × クラスの数) にした"
            "モデルを組み, `models/model.yaml` に置く")
    if example:
        text += (f". 同梱の例 `{example}` から始められる (学習済みの "
                 "wav2vec2-base が出す刻みごとの隠れ状態を, 特徴ごとに "
                 "`nn.BatchNorm1d` でそろえてから刻みごとの `nn.Linear` に"
                 "通す. 頭は学習済みの重みを読むノードの外にあるので, どの作り方"
                 "でも学べる. モデルの作成・選定の段階の「データセットから"
                 "入力と出力を作る」で, 頭の `out_features` がクラスの数に"
                 "なる)")

    return text


# 出力の部品「時間の区間」が config の基準に足す行 (区間に戻す境目と除く
# 秒. 空なら ML-Inference の既定で, 使った値は train.log と推論パッケージ
# に書く)
SEGMENTS_CONFIG = """
# 時間の区間に戻す設定 (推論パッケージにも同じ値を書く). threshold は区間に
# する確率の境目 (0 より大きく 1 より小さい), min_seconds はこれより短い
# 区間と隙間を除く秒. 空なら ML-Inference の既定で, 使った値を train.log に
# 書く
output:
  threshold: null
  min_seconds: null
"""


def denoise_code(problem: dict, stages: dict) -> str:
    """
    出力の部品「雑音の除去」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (使わない)
    stages: dict
        受け渡し (使わない)

    Returns
    ----------
    code: str
        部品の決まった口と, 学習しない相手を呼ぶクラスを定めるコード
    """
    code = Template(DENOISE_CODE).substitute(
        form=literal(ASSEMBLY_OUTPUTS["雑音の除去"]["form"])
    )

    return code


def denoise_size(stages: dict) -> str:
    """
    出力の部品「雑音の除去」の, README の出力の大きさの文を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (使わない. チャンネルの数はデータセットで決まる)

    Returns
    ----------
    text: str
        出力の大きさの文
    """
    text = ("入力と同じ形の波形 (チャンネルの数 × 標本の数. チャンネルの数は"
            "データセットの音声のチャンネルの数)")

    return text


def denoise_data_lines(stages: dict) -> list[str]:
    """
    出力の部品「雑音の除去」の, README の「次にすること」の 1 のレシピの
    値の行を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (正解の音声の列)

    Returns
    ----------
    lines: list[str]
        字下げした箇条の行 (正解の音声の列, タスク, 1 件ごとの前処理,
        正解の手順)
    """
    lines = [
        f"    - 目的変数 (正解の音声の列): `{stages['data']['target']}`, "
        "タスク: `none`. 雑音の入った入力の音声と雑音の無い正解の音声を 1 つ"
        "のフォルダに置き, 正解の表 `metadata.csv` の `file_name` で入力を, "
        "この列で正解の音声を指す (どちらもフォルダからの相対パス)",
        ("    - 1 件ごとの前処理 (`item_steps`): `resample`, `mix_channels`, "
         "`fix_length` で周波数, チャンネル, 長さをそろえる (例 `[{op: "
         "resample, rate: 16000}, {op: mix_channels, channels: 1}, {op: "
         f"fix_length, seconds: {DENOISE_SECONDS}}}]`). 推論でも, そろえた"
         "秒までしか見ない"),
        ("    - 正解の手順 (`target_steps`): `align_audio` で正解の音声を入力"
         "と同じ形にそろえる (値は 1 件ごとの前処理から読むので, 引数は"
         "書かない)"),
    ]

    return lines


def denoise_model_text(stages: dict) -> str:
    """
    出力の部品「雑音の除去」の, README の「次にすること」の 2 の初めの文を
    作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (勧める同梱の例)

    Returns
    ----------
    text: str
        入力と出力の決まり (勧める例があれば例の名前と形も)
    """
    example = stages["model"]["example"]
    text = ("入力をデータセットの入力 (雑音の入った波形. 名前は問わない) に"
            "し, 出力を入力と同じ形の波形 (件数 × チャンネルの数 × 標本の数) "
            "にしたモデルを組み, `models/model.yaml` に置く")
    if example:
        text += (f". 同梱の例 `{example}` から始められる (1 次元の畳み込みで"
                 "雑音にあたる差分を推定し, 入力の波形に足す. モデルの作成・"
                 "選定の段階の「データセットから入力と出力を作る」で, "
                 "チャンネルの数がデータセットに合う)")

    return text


# 出力の部品「数値の配列」が config の基準に足す行 (学習の loss. 空なら
# 問題の設定で選んだ指標に合うもので, 使った値は train.log に書く)
ARRAY_CONFIG = """
# 学習の loss. mse (差の二乗の平均) か l1 (差の絶対値の平均). どちらも
# チャンネルごとに標準化した値で求める. 空なら問題の設定で選んだ指標に
# 合わせる (MAE なら l1, 他は mse). 使った値を train.log に書く
output:
  loss: null
"""


# ARRAY_CODE の, 正解が実数か複素数かで替わる所 (1 つ目が実数, 2 つ目が
# 複素数). 複素数の正解は, 位相が変わらないように平均を引かずに標準化し,
# 誤差は差の大きさで数える
ARRAY_TARGET_PIECES = {
    "complex_note": ("", """
# 正解は複素数 (complex64). 標準化では, 位相が変わらないように平均を引かない
# (center は 0. scale は標準偏差の代わりに, 大きさの二乗平均平方根 (RMS)).
# 誤差は, 予測と正解の差の大きさで数える (大きさの二乗は, 実部の差の二乗と
# 虚部の差の二乗の和)"""),
    "kind": ("float32", "complex64"),
    "read_target": ("y.float()", "y.to(torch.complex64)"),
    "read_output": ("output.float()", "output.to(torch.complex64)"),
    "resize": ("""            prediction = nn.Upsample(
                size=tuple(self.size), mode=LINEAR_MODES[len(self.size)],
                align_corners=False
            )(prediction)""", """            # 補間は複素数を受けないので, 実部と虚部を別々に
            resize = nn.Upsample(
                size=tuple(self.size), mode=LINEAR_MODES[len(self.size)],
                align_corners=False
            )
            prediction = torch.complex(resize(prediction.real),
                                       resize(prediction.imag))"""),
    "scale_lines": ("""\
    # チャンネルごとの標準化の値 (float64 で数える. 値の変わらないチャン
    # ネルの幅は 1 にし, 0 で割らない)
    parts = [y_train[:, index].double() for index in range(width)]
    scale = torch.stack([part.std() for part in parts])""", """\
    # チャンネルごとの標準化の値 (大きさから float64 で数える. 値が全て 0 の
    # チャンネルの幅は 1 にし, 0 で割らない)
    parts = [y_train[:, index].abs().double() for index in range(width)]
    scale = torch.stack([part.pow(2).mean().sqrt() for part in parts])"""),
    "center": ("torch.stack([part.mean() for part in parts])",
               "torch.zeros(width, dtype=torch.float64)"),
    "average": ("y_train.mean(dim=0, dtype=torch.float64).float()",
                "y_train.mean(dim=0, dtype=torch.complex128).to(\n"
                "            torch.complex64\n        )"),
    "error_lines": ("""\
    estimate, target = output.float(), targets[0]
    loss = LOSSES[state["loss"]](estimate, target)
    error = (estimate - target) * channel_values(state["scale"], estimate)""",
                    """\
    # (loss は複素数を受けないので, 差の大きさを 0 と比べる)
    estimate, target = output.to(torch.complex64), targets[0]
    gap = (estimate - target).abs()
    loss = LOSSES[state["loss"]](gap, torch.zeros_like(gap))
    error = gap * channel_values(state["scale"], gap)"""),
    "flat": ('channel_values(state["center"], average[None])[0]',
             "average.mean(dim=tuple(range(1, average.dim())),\n"
             "                            keepdim=True)"),
}

# ARRAY_CODE の, 入力を返す相手の所 (1 つ目が入力のまま返す場合, 2 つ目が
# 入力だけが複素数なので大きさを返す場合)
ARRAY_INPUT_PIECES = {
    "input_name": ("入力をそのまま", "入力の大きさを"),
    "given_name": ("入力", "入力の大きさ"),
    "input_key": ("input_rmse", "magnitude_rmse"),
    "linear_key": ("linear_rmse", "linear_magnitude_rmse"),
}

# ARRAY_CODE の 1 バッチの確認で, 出力が複素数かを確かめる所. 1 つ目が正解も
# 複素数の場合, 2 つ目が入力だけが複素数の場合 (入力も正解も実数なら無し)
COMPLEX_OUTPUT_CHECKS = ("""\
    # 複素数の正解には, 複素数の出力 (実数のままでは位相を学べない)
    if isinstance(output, torch.Tensor) and not output.is_complex():
        problem = ("モデルの出力が実数ですが, 正解は複素数です. README の"
                   "「次にすること」の 2 で, 出力を複素数にしてください "
                   "(実部と虚部を別々のチャンネルで出すモデルなら, 最後に "
                   "complex.FromChannels を足す)")
        return problem, {}

""", """\
    # 実数の正解には, 実数の出力 (複素数のままでは虚部が捨てられる)
    if isinstance(output, torch.Tensor) and output.is_complex():
        problem = ("モデルの出力が複素数ですが, 出力は実数にする必要があり"
                   "ます. README の「次にすること」の 2 でモデルを直してくだ"
                   "さい (大きさを答えにするモデルなら, 最後に "
                   "complex.ToPolar を足し, その magnitude を出力にする)")
        return problem, {}

""")


def array_complex(stages: dict) -> tuple[bool, bool]:
    """
    入れた数値の配列の, 入力と正解が複素数かを受け渡しから返す関数

    Parameters
    ----------
    stages: dict
        受け渡し (data の complex. 実数だけのデータには無い)

    Returns
    ----------
    sides: tuple[bool, bool]
        入力と正解が複素数か
    """
    found = stages["data"].get("complex") or {}
    sides = (bool(found.get("input")), bool(found.get("target")))

    return sides


def array_pieces(stages: dict) -> dict[str, str]:
    """
    ARRAY_CODE の, 入力と正解が複素数かで替わる所に入れる文を返す関数

    Parameters
    ----------
    stages: dict
        受け渡し

    Returns
    ----------
    pieces: dict[str, str]
        ARRAY_CODE の差し替える所の名前から, 入れるコード
    """
    # 正解が実数なら, 複素数の入力を返す相手は大きさを返す
    given, target = array_complex(stages)
    magnitude = given and not target
    pieces = {name: texts[target]
              for name, texts in ARRAY_TARGET_PIECES.items()}
    pieces.update({name: texts[magnitude]
                   for name, texts in ARRAY_INPUT_PIECES.items()})
    pieces["read_input"] = ("x.to(torch.complex64)" if target
                            else "x.abs()" if given else "x.float()")
    kinds = {"入力": "複素数" if given else "実数",
             "正解": "複素数" if target else "実数"}
    pieces["written_kinds"] = literal(kinds)
    pieces["check_kind"] = (COMPLEX_OUTPUT_CHECKS[0] if target
                            else COMPLEX_OUTPUT_CHECKS[1] if given else "")

    return pieces


def array_code(problem: dict, stages: dict) -> str:
    """
    出力の部品「数値の配列」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (使わない)
    stages: dict
        受け渡し (選んだ指標から, 学習の loss の既定と記録する誤差の名前.
        入力と正解が複素数か)

    Returns
    ----------
    code: str
        部品の決まった口と, 学習しない相手を呼ぶクラスを定めるコード
    """
    # 選んだ指標が小さくなる loss (loss を選んだ場合は RMSE で判定する)
    absolute = stages["training"]["metric"] == "mae"
    code = Template(ARRAY_CODE).substitute(
        form=literal(ASSEMBLY_OUTPUTS["数値の配列"]["form"]),
        loss=literal("l1" if absolute else "mse"),
        recorded=literal(REGRESSION_METRICS["mae" if absolute
                                            else "rmse"][0]),
        relative_name=literal(METRIC_NAMES["relative_l2"]),
        **array_pieces(stages)
    )

    return code


def array_size(stages: dict) -> str:
    """
    出力の部品「数値の配列」の, README の出力の大きさの文を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (使わない. 正解の配列の形はデータセットで決まる)

    Returns
    ----------
    text: str
        出力の大きさの文
    """
    text = ("`target_shape` (ML-EDA の `model_inputs` が返す, 正解の配列の"
            "チャンネルの数と空間の大きさ) と同じ")

    return text


def array_data_lines(stages: dict) -> list[str]:
    """
    出力の部品「数値の配列」の, README の「次にすること」の 1 のレシピの
    値の行を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (正解の配列の列. 入力と正解が複素数か)

    Returns
    ----------
    lines: list[str]
        字下げした箇条の行 (正解の配列, 1 件ごとの前処理, 正解の手順,
        分け方)
    """
    # 複素数の配列は, 位相が変わらないように大きさだけをそろえる
    given, target = array_complex(stages)
    standard = (" (複素数の入力は, 位相が変わらないように平均を引かず, "
                "大きさの二乗平均平方根 (RMS) で割る)" if given else "")
    scale = ("大きさの二乗平均平方根 (RMS) で割って行う (位相が変わらない"
             "ように平均は引かない)" if target else "平均と標準偏差で行う")
    lines = [
        f"    - 目的変数 (正解の配列): `{stages['data']['target']}`, "
        "タスク: `regression`. 入力と正解は, 1 つの `.npz` の 2 つの配列 "
        "(先頭の軸が件) か, フォルダの `inputs` と `targets` に置いた同じ"
        "名前の `.npy` (1 件 1 ファイル) で用意する",
        ("    - 1 件ごとの前処理 (`item_steps`): `standardize_array` で入力を"
         f"チャンネルごとに標準化する{standard}"),
        ("    - 正解の手順 (`target_steps`): `align_array` で正解の配列を"
         "チャンネル, 空間の順の並びにそろえる. 値は元の単位のまま書き出し, "
         f"標準化は train.py が学習用の{scale}"),
        ("    - 分割: 同じ計算や同じ対象から取った件があるなら, その列で"
         "グループごとに分ける (`split` の `method: group` と `column`). "
         "よく似た件が学習用とテスト用に分かれると, 新しい件での良さを高く"
         "測ってしまうため"),
    ]

    return lines


def array_model_text(stages: dict) -> str:
    """
    出力の部品「数値の配列」の, README の「次にすること」の 2 の初めの文を
    作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (入力と正解が複素数か. 書き出した後にデータを替えることも
        あるので, 形は見ずに, どの形に例があるかを全て書く)

    Returns
    ----------
    text: str
        入力と出力の決まりと, 同梱の例の名前と形の合わせ方, 例が無い形
    """
    # 正解が複素数なら複素数の例. 片方だけが複素数なら, 例に足す部品も
    given, target = array_complex(stages)
    examples = COMPLEX_MODEL_EXAMPLES if target else ARRAY_MODEL_EXAMPLES
    names = ", ".join(f"空間が {count} 次元なら `{name}`"
                      for count, name in examples.items())
    kinds = ["複素数の配列" if side else "配列" for side in (given, target)]
    added = ""
    if target and not given:
        added = ("入力が実数なので, 例の入力の `dtype` を `float32` に替え, "
                 "入力のすぐ後に, 実数を複素数にする部品 "
                 "`complex.FromRealImag` を足す. ")
    elif given and not target:
        added = ("入力が複素数なので, 例の入力の `dtype` を `complex64` に"
                 "替え, 入力のすぐ後に, 実部と虚部を別々のチャンネルに分ける"
                 "部品 `complex.ToChannels` を足し, 入力のチャンネル数を"
                 "受け取っている層の `in_channels` を全て 2 倍にする "
                 "(`field_to_field` の例では "
                 + " と ".join(f"`{name}`" for name in FIELD_INPUT_LAYERS)
                 + f" の {len(FIELD_INPUT_LAYERS)} つ). ")
    short = ("" if target else
             f", 入力の空間の軸が {MIN_ARRAY_SIZE} より短い配列")
    text = (f"入力をデータセットの入力 (標準化した{kinds[0]}. 名前は問わない)"
            f" にし, 出力を正解と同じ形の, 標準化した{kinds[1]}にしたモデルを"
            "組み, `models/model.yaml` に置く (train.py と推論パッケージが"
            f"元の単位に戻す). 同梱の例から始められる ({names}). 例の大きさ"
            "は, ML-ModelControl の `array_values` に例の名前と 1 件の入力と"
            "正解の形を渡し, 返った値を `adapt_example` に渡して合わせる. "
            f"{added}空間が 3 次元の配列, 入力と正解で空間の次元の数が違う"
            "配列 (1 件に 1 つの値から場を出す, 2 次元の場から 1 次元の並びを"
            f"出す, など){short}には例が無いので, 正解と同じ形を出すモデルを"
            "自分で組む")

    return text


# 出力の部品「文」の README の「次にすること」の 1 に, 学習済みの重みを元に
# 学ぶときだけ足す 1 件ごとの前処理の案内 (入力の種類ごと). 列の予測の
# 画像のテンプレートは tv.Model の resnet18 を勧めて前処理が違うので, 列の予測の
# 案内 (skeleton.py の BASED_CONTENT_DATA) とは分ける
TEXT_ITEM_LINES = {
    "image": ("`pretrained_image_processor` で, 文を出すノードと同じ学習済みの"
              "モデルの画像の前処理をかける (例 `[{op: "
              "pretrained_image_processor, model: "
              "nlpconnect/vit-gpt2-image-captioning}]`). 大きさ, 色の形式, "
              "正規化は前処理がそのモデルに合わせるので, `resize` と "
              "`normalize` は置かない. 入力の名前と形もそのモデルで決まる "
              "(ViT は `pixel_values` の `[None, 3, 224, 224]`)"),
}


def text_data_lines(stages: dict) -> list[str]:
    """
    出力の部品「文」の, README の「次にすること」の 1 のレシピの値の行を
    作る関数

    Parameters
    ----------
    stages: dict
        受け渡し

    Returns
    ----------
    lines: list[str]
        字下げした箇条の行 (正解の文の列, タスク, 正解の文の手順. 表の
        1 列を文として読むなら, 先頭にその列も. 学習済みの重みを元に学ぶなら,
        入力の種類ごとの 1 件ごとの前処理も)
    """
    # 表の 1 列を文として読む設定は, レシピでなく読み込みに渡す
    options = (stages["data"].get("source") or {}).get("options") or {}
    column = options.get("text_column")
    lines = [
        f"    - 入力の文の列 (読み込みの設定の `text_column`): `{column}`. "
        "表の 1 行を 1 件の文として読む"
    ] if column else []
    lines += [
        f"    - 目的変数 (正解の文): `{stages['data']['target']}`, タスク: "
        "`none`",
        ("    - 正解の文の手順 (`target_steps`): `pretrained_tokenizer` で, "
         "文を出すノードと同じ学習済みのモデルの tokenizer にする. tokenizer が"
         "言語や課題を受けるモデルなら `language` と `task` も書ける"),
    ]

    # 決まった書き方の文を出すなら, 改行と字下げが残る学習済みのモデル
    writer = writer_of(stages)
    if writer is not None:
        lines.append(
            "    - 文を番号にする学習済みのモデル: 元の文と正解の文の両方の手順の"
            f" `model` を `{writer}` にする (翻訳のモデルや日本語の T5 は, "
            "改行と字下げを空白に変えるので向かない). 元の文が日本語なら "
            f"`{MULTILINGUAL_WRITER}` にし, 並びの長さ `length` を増やす "
            "(日本語の 1 文字を 3 個の番号に分けるため. 長さを超えた文は後ろ"
            "が切れる)"
        )

    # 戻し方 ctc の例があれば, 戻し方がモデルで決まることと特徴の抽出の秒
    if (stages["model"]["example"], "ctc") in DECODING_EXAMPLES:
        lines.append(
            "    - 文の戻し方: 学習済みのモデルの設定の `architectures` が "
            "`ForCTC` で終わる (CTC の頭を持つ) モデルなら, 正解の文の手順が"
            "レシピに `decoding: ctc` を残し, train.py は CTC で学ぶ. 波形を"
            "受けるモデル (wav2vec2 など) の特徴の抽出には `seconds` "
            "(そろえる秒) を書く"
        )

    # 学習済みの重みを元に学ぶなら, 入力も同じモデルの前処理にそろえる
    kind = stages["data"].get("content_kind")
    if stages["assembly"]["method_part"] == "based" and (
        kind in TEXT_ITEM_LINES
    ):
        lines.append("    - 1 件ごとの前処理 (`item_steps`): "
                     + TEXT_ITEM_LINES[kind])

    return lines


def text_model_text(stages: dict) -> str:
    """
    出力の部品「文」の, README の「次にすること」の 2 の初めの文を作る関数

    Parameters
    ----------
    stages: dict
        受け渡し (勧める同梱の例と入力の種類)

    Returns
    ----------
    text: str
        入力と出力の決まり (勧める例があれば例の名前も). 勧める例が戻し方で
        替わるなら, CTC で文を出すモデルの決まりと例も
    """
    # 文の入力は 2 つあるので, データセットの入力と同じ名前で受ける
    example = stages["model"]["example"]
    data = ("データセットの入力 `input_ids`, `attention_mask` (同じ名前に"
            "する)" if stages["data"].get("content_kind") == "text"
            else "データセットの入力")
    text = (f"入力を, {data}と, `decoder_input_ids` (教師の文の番号の"
            "並び) にし, 出力を語彙ごとの logits にしたモデルを組み, "
            "`models/model.yaml` に置く"
            + (f". 同梱の例 `{example}` から始められる" if example else "")
            + (". 例の `model_name` は, 正解の文の手順の `model` と同じ名前に"
               "替える" if writer_of(stages) is not None else ""))

    # 戻し方 ctc の例があれば, CTC の頭を持つ学習済みのモデルの組み方も
    ctc = DECODING_EXAMPLES.get((example, "ctc"))
    if ctc is not None:
        text += (". CTC で文を出す学習済みのモデル (レシピの正解の文の手順の"
                 "戻し方 `decoding` が `ctc`) なら, 入力をデータセットの入力"
                 "だけにし, 出力を刻みごとの語彙の logits にする. 文を出す"
                 f"ノードは `{TEXT_DECODINGS['ctc']['unit']}` で, 同梱の例 "
                 f"`{ctc}` から始められる")

    return text


# 出力の部品. キーは frames.py の OUTPUT_PARTS のキー.
# id は識別子 (出力の形 1 つに部品が 1 つなら問題の設定の出力の形と同じ
# 綴り. 音声は雑音の除去と音声合成の 2 つが使うので denoise), frame は枠,
# role, output,
# kind, inputs は受ける組 (役割, 出力の形, 正解の種類, 入力の種類), task は
# データセットのタスク, shape は 1 件あたりの出力の形, aligned は出力が入力
# にそろうか, procedure は推論の手順 (戻し方で変わる部品は aligned と
# procedure の代わりに, 戻し方ごとの値の decodings を持つ. 文は frames.py の
# TEXT_DECODINGS), width は最後の次元の大きさのキー (数はコードの
# output_width が求める), metrics は判定の表とテスト用の評価で数えられる
# 指標, form は推論パッケージの出力の形 (ML-Inference の FORM_NAMES),
# imports は学習のスクリプトがライブラリから読む名前, 任意の pandas は学習の
# スクリプトで pandas を pd として読み込むか, code はコードを作る
# 関数, size は README の出力の大きさの文を作る関数. 任意の ports は, 定め
# なくてよい口 (OPTIONAL_PORTS) のうち部品が定めるもの. 任意の selectable は
# 最良を選ぶ指標に選べる指標 (無ければ metrics. metrics に無い指標を選ぶと,
# 判定は metrics の先頭で数える), data_lines と model_text は README の
# 「次にすること」の 1 と 2 の文を作る関数, config は config の基準に足す
# 行, counted は判定の表の説明で言う比べ方 (「正解の列ごとに」と「行ごと
# の」の代わり). 型 assembly で書き出す部品は, 問題の設定で決まる名乗り (id, role,
# inputs, shape, width) を frames.py の ASSEMBLY_PAIRS から取る
ASSEMBLY_OUTPUTS: dict[str, dict[str, Any]] = {
    "クラス": {
        "id": "class", "frame": "column", "role": "predict",
        "output": "class", "kind": "column",
        "inputs": ("table", "image", "text", "audio"),
        "task": "classification", "shape": "vector", "aligned": False,
        "procedure": None, "width": "classes",
        "metrics": ("accuracy", "loss"), "form": "class",
        "ports": ("bundle_decision",),
        "imports": {
            "ml_eda": ("STEPS", "STEP_NAMES", "load_data"),
            "ml_inference": ("class_rivals", "item_scores"),
        },
        "pandas": True,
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
    "文": {
        **ASSEMBLY_PAIRS["文"], "frame": "generate", "output": "text",
        "kind": "text", "task": None, "decodings": TEXT_DECODINGS,
        "metrics": ("cer",),
        "selectable": ("cer", "loss"), "form": "text",
        "imports": {
            "ml_inference": ("fixed_start", "make_generator",
                             "run_procedure", "text_errors", "text_rivals"),
            "ml_inference.texts": ("pretrained_text",),
            "ml_modelcontrol": ("load_spec",),
            "transformers": ("AutoConfig", "AutoTokenizer",
                             "GenerationConfig"),
        },
        "code": text_code, "size": text_size,
        "data_lines": text_data_lines, "model_text": text_model_text,
    },
    "時間の区間": {
        **ASSEMBLY_PAIRS["時間の区間"], "frame": "items",
        "output": "segments", "kind": "segments", "task": None,
        "aligned": True, "procedure": None,
        "metrics": ("segment_error",),
        "selectable": ("segment_error", "loss"), "form": "segments",
        "ports": ("count_target",),
        "imports": {
            "json": ("loads",),
            "ml_eda": ("model_inputs",),
            "ml_inference": ("segment_error", "segment_seconds",
                             "segments_from_logits"),
            "ml_inference.segments": ("DEFAULT_MIN_SECONDS",
                                      "DEFAULT_THRESHOLD",
                                      "check_segment_settings"),
        },
        "code": segments_code, "size": segments_size,
        "data_lines": segments_data_lines,
        "model_text": segments_model_text, "config": SEGMENTS_CONFIG,
    },
    "雑音の除去": {
        **ASSEMBLY_PAIRS["雑音の除去"], "frame": "generate",
        "output": "audio", "kind": "audio", "task": None,
        "aligned": True, "procedure": None,
        "metrics": ("si_sdr",),
        "selectable": ("si_sdr", "loss"), "form": "audio",
        "imports": {
            "ml_eda": ("model_inputs",),
            "ml_inference": ("si_sdr",),
        },
        "code": denoise_code, "size": denoise_size,
        "data_lines": denoise_data_lines,
        "model_text": denoise_model_text,
    },
    "数値の配列": {
        **ASSEMBLY_PAIRS["数値の配列"], "frame": "items",
        "output": "array", "kind": "array", "task": None,
        "aligned": False, "procedure": None,
        "metrics": ("rmse", "mae"),
        "selectable": ("rmse", "mae", "loss"), "form": "array",
        "ports": ("column_names", "log_test", "marked_rows"),
        "counted": ("チャンネルごとに", "件ごとの"),
        "imports": {
            "csv": ("writer",),
            "ml_eda": ("model_inputs",),
            "ml_inference": ("array_errors", "relative_l2_note"),
            "ml_inference.arrays": ("by_channels", "shape_gap"),
        },
        "code": array_code, "size": array_size,
        "data_lines": array_data_lines,
        "model_text": array_model_text, "config": ARRAY_CONFIG,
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
        "imports": {"copy": ("deepcopy",), "importlib": ("metadata",),
                    "json": ("loads",),
                    "ml_eda": ("model_inputs",),
                    "ml_modelcontrol": ("load_spec", "pretrained_info"),
                    "typing": ("Callable",)},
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
    selectable = part.get("selectable", part["metrics"])
    if metric not in selectable:
        raise ValueError(
            f"枠 {part['frame']} の出力の部品「{name}」は指標 {metric} を"
            f"記録できません ({'、'.join(selectable)} のどれかにして"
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
