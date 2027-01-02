"""
テンプレートの型ごとに, 最良を選ぶ指標と代わりの指標をテンプレートが記録するかを確認する
テスト

指標の表 (METRICS) に行を足したときに, 次の 2 つを見つけるためのテスト

- 選べるのにテンプレートが記録せず, 記録しない目印 (recorded: False) も無い
  指標
- 指標の名前で分かれる所 (REPORTED_BASELINE, METRIC_TITLES, 代わりの
  指標) の食い違い
"""

import re
from pathlib import Path
from typing import Callable

import pytest

from ml_quest import (
    METRIC_NAMES, METRICS, SKELETON_TYPES, answer, check, example_problem,
    get_value, metric_recorded, project_error, questions, skeleton_type
)
from ml_quest.check import stand_in_metric
from ml_quest.handoff import LOSS_MONITORED, training_of
from ml_quest.policy_skeleton import MONITOR_NAMES
from ml_quest.problem import choice_fits, set_value
from ml_quest.questions import METRIC_TITLES, REPORTED_BASELINE, TRAINED
from ml_quest.skeleton import make_project, with_other_metric
from test_anomaly_skeleton import anomaly_problem
from test_other_metric import CASES, with_other

# 役割の場所
PART = "ml.parts.0"

# 学習するテンプレートの型ごとの, 検証で記録する名前 (valid/<名前>. RMSE は
# 二乗誤差の mse で監視する)
RECORDED = {
    "column": {"loss", "accuracy", "mae", "mse", "position_error",
               "within_tolerance"},
    "items": {"loss", "iou", "miou", "chamfer"},
    "anomaly": {"loss", "average_precision", "precision_at_k"},
    "demand": {"loss", "mae", "pinball_loss"},
    "generate": {"loss", "fid"},
    "table": {"loss", "column_distance"},
    "rank": {"loss", "recall_at_k", "ndcg"},
    "group": {"loss", "silhouette"},
    "uplift": {"loss", "qini"},
    "price": {"loss", "mae"},
    "policy": {"loss", "reward"},
    "assembly": {"loss", "si_sdr"},
}

# 型ごとの問題と代わりの指標 (その他の指標のテストの組と, 画像を読む
# 列の予測と, 位置を決めて動かす型の回帰)
TYPE_CASES: list[tuple[str, Callable[[], dict], str]] = [
    *CASES,
    ("image", lambda: example_problem("図形の写真の仕分け (自前の学習)"),
     "accuracy"),
    ("move", lambda: move_problem(), "mae"),
    ("speech", lambda: speech_problem(), "loss"),
    ("segments", lambda: segments_problem(), "loss"),
    ("denoise", lambda: denoise_problem(), "si_sdr"),
    ("array", lambda: array_problem(), "rmse"),
]

# 書き出せるテンプレートが無い組 (役割と正解の種類) と, その理由. 指標の表で
# この組に合う行は確かめる組 (TYPE_CASES) に無くてよい. テンプレートの無い組
# に合う行がここに無ければ, テストが落ちる
NO_SKELETON = {
    ("predict", "point_labels"): "点ごとのクラスを予測するテンプレートが無い",
    ("predict", "boxes"): "バウンディングボックスを予測するテンプレートが無い",
    ("predict", "position"): "座標を予測するテンプレートが無い",
    ("predict", "structured"): "構造化された生成物を予測するテンプレートが無い",
    ("generate", "text"): "文を生成するテンプレートが無い",
    ("generate", "point_cloud"): "点群を生成するテンプレートが無い",
    ("generate", "structured"): "構造化された生成物を生成するテンプレートが無い",
    ("act", "action"): "観測から動作を決めるテンプレートが無い",
}

# 学習のスクリプトで検証の値を記録する辞書と, その鍵を取る正規表現
# (テンプレートの記録の書き方を変えたら, 正規表現も直す)
RECORD_DICT = re.compile(r"\b(?:outputs|metrics) = \{(.*?)\}", re.S)
RECORD_KEY = re.compile(r'"(\w+)":')
RECORD_ITEM = re.compile(r'\boutputs\["(\w+)"\] =')


def move_problem() -> dict:
    """
    総菜の例を回帰にし, 位置を決めて動かす型を答えた問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        書き出せる問題の設定 (最良を選ぶ指標は MAE)
    """
    # 型は回帰でだけ選べるので, タスクを先に答える
    problem = answer(example_problem("総菜を作る量"), f"{PART}.task",
                     "regression")
    problem = answer(problem, "action.decision",
                     {"type": "move", "tolerance": 0.02,
                      "failure_cost": 300})
    problem = answer(problem, f"{PART}.target.frame", "robot")

    return problem


def speech_problem() -> dict:
    """
    総菜の例を, 音声から文を出す問題 (型 assembly) にした問題の設定を作る
    関数 (データは入れず, 読み込みの名前だけを書く)

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        書き出せる問題の設定 (最良を選ぶ指標は CER)
    """
    # 正解の文の列を使えるデータの列に足してから答える
    problem = example_problem("総菜を作る量")
    columns = [*get_value(problem, "information.columns"), "text"]
    for key, value in (("information.columns", columns),
                       (f"{PART}.target.kind", "text"),
                       (f"{PART}.output", "text"),
                       (f"{PART}.evaluation.metric", "cer")):
        problem = answer(problem, key, value)
    set_value(problem, "data.loader", "audio_folder")
    problem = answer(problem, f"{PART}.target.column", "text")

    return problem


def segments_problem() -> dict:
    """
    総菜の例を, 音声の中の時間の区間を出す問題 (型 assembly) にした問題の
    設定を作る関数 (データは入れず, 読み込みの名前だけを書く)

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        書き出せる問題の設定 (最良を選ぶ指標は区間の誤り率)
    """
    # 区間の列を使えるデータの列に足してから答える
    problem = example_problem("総菜を作る量")
    columns = [*get_value(problem, "information.columns"), "segments"]
    for key, value in (("information.columns", columns),
                       (f"{PART}.target.kind", "segments"),
                       (f"{PART}.output", "segments"),
                       (f"{PART}.evaluation.metric", "segment_error")):
        problem = answer(problem, key, value)
    set_value(problem, "data.loader", "audio_folder")
    problem = answer(problem, f"{PART}.target.column", "segments")

    return problem


def denoise_problem() -> dict:
    """
    総菜の例を, 音声からノイズを除く問題 (型 assembly) にした問題の設定を
    作る関数 (データは入れず, 読み込みの名前だけを書く)

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        書き出せる問題の設定 (最良を選ぶ指標は SI-SDR)
    """
    # 正解の音声の場所の列を使えるデータの列に足してから答える
    problem = example_problem("総菜を作る量")
    columns = [*get_value(problem, "information.columns"), "clean"]
    for key, value in (("information.columns", columns),
                       (f"{PART}.target.kind", "audio"),
                       (f"{PART}.output", "audio"),
                       (f"{PART}.evaluation.metric", "si_sdr")):
        problem = answer(problem, key, value)
    set_value(problem, "data.loader", "audio_folder")
    problem = answer(problem, f"{PART}.target.column", "clean")

    return problem


def array_problem() -> dict:
    """
    総菜の例を, 数値の配列から数値の配列を出す問題 (型 assembly) にした
    問題の設定を作る関数 (データは入れず, 読み込みの名前だけを書く)

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        書き出せる問題の設定 (最良を選ぶ指標は RMSE)
    """
    # 正解の列は読み込みが決めるので問わない
    problem = example_problem("総菜を作る量")
    for key, value in ((f"{PART}.target.kind", "array"),
                       (f"{PART}.output", "array"),
                       (f"{PART}.evaluation.metric", "rmse")):
        problem = answer(problem, key, value)
    set_value(problem, "data.loader", "array_file")

    return problem


def monitored(problem: dict, metric: str) -> str:
    """
    最良を選ぶ指標から, 学習で監視する名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    metric: str
        最良を選ぶ指標

    Returns
    ----------
    name: str
        監視する名前 (RMSE は二乗誤差の mse, 生成して数える指標は loss.
        正解が数値の配列なら, 単位の違うチャンネルが釣り合うように, どの
        指標でも標準化した単位の loss)
    """
    kind = get_value(problem, f"{PART}.target.kind")
    name = ("loss" if kind == "array" or metric in LOSS_MONITORED
            else "mse" if metric == "rmse" else metric)

    return name


def fitting_metrics(problem: dict) -> list[str]:
    """
    今の答えに合う最良を選ぶ指標の値を, その他を除いて並べる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    metrics: list[str]
        指標の値 (METRICS の順. 同じ値は 1 つ)
    """
    # 問いの選択肢と同じ絞り方
    metrics = list(dict.fromkeys(
        item["value"] for item in METRICS
        if item["value"] != "other" and choice_fits(problem, item)
    ))

    return metrics


def metric_pairs() -> list:
    """
    型ごとの問題と, その問題で選べる指標の組を並べる関数

    Parameters
    ----------
    None

    Returns
    ----------
    pairs: list
        pytest.param (型の名前, 問題を作る関数, 指標)
    """
    # テンプレートが記録しない組の指標は, 代わりの指標で選ぶので除く
    pairs = []
    for label, make, _ in TYPE_CASES:
        problem = make()
        for metric in fitting_metrics(problem):
            if metric_recorded(problem, metric):
                pairs.append(pytest.param(label, make, metric,
                                          id=f"{label}-{metric}"))

    return pairs


def script_names(problem: dict, project: Path) -> set[str]:
    """
    書き出した学習のスクリプトが検証で記録する名前を集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        書き出すプロジェクト

    Returns
    ----------
    names: set[str]
        学習の 1 歩の出力 (outputs) と検証の指標 (metrics) の辞書の鍵
    """
    # 辞書の中の鍵と, 後から足す鍵
    make_project(problem, project, accept_errors=True)
    text = (project / "train.py").read_text("utf-8")
    names = set(RECORD_ITEM.findall(text))
    for body in RECORD_DICT.findall(text):
        names |= set(RECORD_KEY.findall(body))

    return names


def assert_recorded(problem: dict, project: Path) -> str:
    """
    受け渡しの監視の名前が, 型ごとの記録する名前の表 (RECORDED) にあり,
    書き出したスクリプトでも記録されることを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き出せるもの)
    project: Path
        書き出すプロジェクト

    Returns
    ----------
    name: str
        監視する名前 (valid/ を除いたもの)
    """
    # 方策は ML-Found の方策の学習が記録するので, テンプレートの監視の名前の
    # 表と照合する
    kind = skeleton_type(problem)
    monitor = training_of(problem)["monitor"]
    assert monitor.startswith("valid/")
    name = monitor[len("valid/"):]
    assert name in RECORDED[kind], (kind, name)
    if kind == "policy":
        assert monitor in MONITOR_NAMES
    else:
        assert name in script_names(problem, project), (kind, name)

    return name


@pytest.mark.parametrize("label, make, metric", metric_pairs())
def test_metric_recorded(
    tmp_path: Path, label: str, make: Callable[[], dict], metric: str
) -> None:
    """
    型ごとに, 選べる指標のそれぞれで書き出し, テンプレートが記録することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    label: str
        型の名前 (テストの名前)
    make: Callable[[], dict]
        書き出せる問題の設定を作る関数
    metric: str
        最良を選ぶ指標

    Returns
    ----------
    None
    """
    # 書き出せて, 受け渡しはその指標で監視する
    problem = answer(make(), f"{PART}.evaluation.metric", metric)
    assert project_error(problem) is None, label
    assert training_of(problem)["metric"] == metric
    name = assert_recorded(problem, tmp_path / "project")
    assert name == monitored(problem, metric)


@pytest.mark.parametrize("label, make, stand_in", TYPE_CASES,
                         ids=[case[0] for case in TYPE_CASES])
def test_stand_in_recorded(
    tmp_path: Path, label: str, make: Callable[[], dict], stand_in: str
) -> None:
    """
    型ごとに, その他の指標の代わりの指標が, 同じ問題で選べる指標であり,
    テンプレートが記録することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    label: str
        型の名前 (テストの名前)
    make: Callable[[], dict]
        書き出せる問題の設定を作る関数
    stand_in: str
        代わりの指標

    Returns
    ----------
    None
    """
    # 代わりの指標は今の値で, 同じ問題で選べる指標の 1 つ
    problem = with_other(make())
    assert stand_in_metric(problem) == stand_in
    assert stand_in in fitting_metrics(make()), label
    assert training_of(problem)["metric"] == stand_in
    assert assert_recorded(problem, tmp_path / "project") == monitored(
        problem, stand_in
    )


def test_metric_types_covered() -> None:
    """
    全てのテンプレートの型を確かめていることと, 異常の検知の距離に基づく度合い
    では指標を問わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 型は全て学習する. 問題の組から全て見つかり, 型の一覧に一致する (式で
    # 組み立てる型は書いた式の値を残し, 部品で組む型は正解と比べない)
    found = {skeleton_type(make()) for _, make, _ in TYPE_CASES}
    assert found == set(RECORDED) == set(SKELETON_TYPES) - {
        "compose", "blocks"
    }

    # 異常の検知の距離に基づく度合いは指標を問わず, 受け渡しに指標が無い
    problem = anomaly_problem(score="distance")
    asked = next(item for item in questions(problem)
                 if item["id"] == f"{PART}.evaluation.metric")
    assert not asked["applies"]
    assert training_of(problem) == {"metric": None, "monitor": None,
                                    "mode": None, "other": None}


def test_reported_metrics_fixed() -> None:
    """
    今のやり方の結果を並べる指標 (REPORTED_BASELINE) と, 問いの題に
    出す指標の名前 (METRIC_TITLES) の今の値を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 今のやり方の結果を並べるのは 6 つの指標 (画像の領域の iou と miou は
    # 同じ値). 対象は入力の種類が決まる列の予測と, 画像の領域, 点群. 正解
    # が数値の配列の課題は同じ名前の指標 (rmse と mae) を使うが, 書き出す
    # スクリプトがこの値を使わないので問わない
    reported = ["accuracy", "mae", "rmse", "iou", "miou", "chamfer"]
    assert REPORTED_BASELINE == [
        *TRAINED, {"id": f"{PART}.role", "equals": "predict"},
        {"none": [{"id": f"{PART}.target.kind", "equals": "array"}]},
        {"id": f"{PART}.evaluation.metric", "in": reported},
        {"any": [{"content": True},
                 {"id": f"{PART}.target.kind",
                  "in": ["mask", "point_cloud"]}]},
    ]

    # 題に出す名前は同じ 6 つの指標で, 指標の名前の表 (METRIC_NAMES)
    # と一致する
    assert METRIC_TITLES == {"accuracy": "accuracy", "mae": "MAE",
                             "rmse": "RMSE", "iou": "IoU", "miou": "mIoU",
                             "chamfer": "Chamfer 距離"}
    assert all(METRIC_TITLES[metric] == METRIC_NAMES[metric]
               for metric in reported)

    # 6 つの指標は今のやり方と比べる型 (列の予測のテンプレートと, 画像の領域
    # と点群のテンプレート) で選べる
    selectable = {metric for label, make, _ in TYPE_CASES
                  if skeleton_type(make()) in ("column", "items")
                  for metric in fitting_metrics(make())}
    assert set(reported) <= selectable


def test_metric_rows_covered() -> None:
    """
    指標の表の行が合う役割と正解の種類の組が, 確かめる組か, テンプレートが無い
    組の一覧 (NO_SKELETON) のどちらかに入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 確かめる組の役割と正解の種類
    covered = set()
    for _, make, _ in TYPE_CASES:
        problem = make()
        covered.add((get_value(problem, f"{PART}.role"),
                     get_value(problem, f"{PART}.target.kind")))

    # 行の組ごとに, 確かめる組と一覧のどちらか一方にだけある. 正解の
    # 種類で絞らない組は役割だけで見る. 一覧の組は全て指標の表にある
    rows = set()
    for item in METRICS:
        for fit in item["fits"] if item["value"] != "other" else []:
            if "role" in fit:
                rows |= {(fit["role"], kind)
                         for kind in fit.get("kinds", [None])}
    for role, kind in rows:
        found = any(found_role == role and kind in (None, found_kind)
                    for found_role, found_kind in covered)
        assert found != ((role, kind) in NO_SKELETON), (role, kind)
    assert set(NO_SKELETON) <= rows

    # テンプレートが無い組では, loss (代わりの指標) の他の指標は記録しない目印
    # (recorded: False) を持つ. 付け忘れると, 記録されない指標で監視する
    # 受け渡しになり, 確認の warning も出ないため
    for item in METRICS:
        for fit in item["fits"] if item["value"] != "loss" else []:
            for kind in fit.get("kinds", [None]):
                if (fit.get("role"), kind) in NO_SKELETON:
                    assert fit.get("recorded") is False, (item["value"],
                                                          fit, kind)


def unrecorded_fits() -> list:
    """
    指標の表でテンプレートが記録しない組 (recorded: False) を並べる関数

    Parameters
    ----------
    None

    Returns
    ----------
    fits: list
        pytest.param (指標, 役割, 正解の種類)
    """
    # 行と組の順
    fits = [pytest.param(item["value"], fit["role"], kind,
                         id=f"{item['value']}-{fit['role']}-{kind}")
            for item in METRICS for fit in item["fits"]
            if fit.get("recorded") is False for kind in fit["kinds"]]

    return fits


@pytest.mark.parametrize("metric, role, kind", unrecorded_fits())
def test_unrecorded_metric_stands_in(metric: str, role: str,
                                     kind: str) -> None:
    """
    テンプレートが記録しない指標を選ぶと, 選択肢には出て, 代わりの指標で最良を
    選び, 記録されないことを受け渡しと確認で伝えることを確かめる関数

    Parameters
    ----------
    metric: str
        指標の値
    role: str
        役割
    kind: str
        正解の種類

    Returns
    ----------
    None
    """
    # 役割と正解の種類を直に書いた問題 (テンプレートの無い組も含むので, 答えの
    # 組を断らない書き方)
    problem = example_problem("総菜を作る量")
    for key, value in ((f"{PART}.role", role),
                       (f"{PART}.target.kind", kind),
                       (f"{PART}.evaluation.metric", metric)):
        set_value(problem, key, value)
    assert metric in fitting_metrics(problem)
    assert not metric_recorded(problem, metric)

    # 代わりの指標は今の答えに合いテンプレートが記録する先頭の指標. 受け渡し
    # の other に表の値と向きを残す
    stand_in = stand_in_metric(problem)
    assert stand_in == "loss"
    assert metric_recorded(problem, stand_in)
    training = training_of(problem)
    better = next(item["better"] for item in METRICS
                  if item["value"] == metric)
    assert training["metric"] == stand_in
    assert training["monitor"] == f"valid/{stand_in}"
    assert training["other"] == {"name": metric, "better": better}

    # 確認は指標の問いに warning を 1 つ. 表の名前と記録されないこと
    found = [item for item in check(problem)
             if item["id"] == f"{PART}.evaluation.metric"]
    # 名前の前後の空白は英字で始まるか終わる名前の側だけ
    assert [item["level"] for item in found] == ["warning"]
    name = METRIC_NAMES[metric]
    head = name + (" " if name[-1].isascii() else "")
    inner = (" " if name[0].isascii() else "") + head
    assert found[0]["message"].startswith(
        f"{head}は書き出す学習のスクリプトが記録しない"
    )
    assert f"成功の基準を{inner}で書いていると" in found[0]["message"]


def test_qini_not_for_policy() -> None:
    """
    方策の問題では Qini 係数が選択肢に出ないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 方策の候補は報酬と loss だけ
    problem = next(make() for label, make, _ in TYPE_CASES
                   if label == "policy")
    assert fitting_metrics(problem) == ["reward", "loss"]

    # Qini 係数を選んだ古い答えは, 方策と答えたことと選び直す指標を
    # 書いた error 1 つ
    set_value(problem, f"{PART}.evaluation.metric", "qini")
    found = [item for item in check(problem)
             if item["id"] == f"{PART}.evaluation.metric"]
    assert [item["level"] for item in found] == ["error"]
    assert found[0]["message"] == (
        "指標「Qini 係数」は方策の問題に合いません。「機械学習が続けて自分"
        "で行動を選びますか (方策)」に「はい」と答えたので、最良を選ぶ指標"
        "を「報酬」か「loss」に選び直してください。"
    )


def test_unrecorded_metric_readme() -> None:
    """
    テンプレートが記録しない表の指標は, 書き出したプロジェクトの README と config
    で「テンプレートが記録しない指標」と呼ぶことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 受け渡しの other の名前が表の値なら, その他の指標と呼ばない
    files = {"README.md": "# 見本\n",
             "configs/default/train.yaml": "trainer:\n  monitor: valid/loss"}
    training = {"metric": "loss", "monitor": "valid/loss", "mode": "min",
                "other": {"name": "miou", "better": "higher"}}
    written = with_other_metric(files, training)
    assert "## テンプレートが記録しない指標" in written["README.md"]
    assert "その他の指標" not in written["README.md"]
    assert "# 問題で選んだテンプレートが記録しない指標 miou (大きいほど良い)" in (
        written["configs/default/train.yaml"]
    )


@pytest.mark.parametrize("metric, words", [
    ("pass_rate", "要件を満たした割合は書き出す"),
    ("success_rate", "成功の基準を成功率で書いていると"),
    ("chamfer", "成功の基準を Chamfer 距離で書いていると"),
    ("bleu", "BLEU は書き出す"),
])
def test_unrecorded_warning_spacing(metric: str, words: str) -> None:
    """
    記録しない指標の確認の文で, 日本語の名前の前後に空白を入れず, 英字
    の側だけ空けることを確かめる関数

    Parameters
    ----------
    metric: str
        指標の値
    words: str
        確認の文に入る言葉

    Returns
    ----------
    None
    """
    # 指標に合う組のうち, 記録しない先頭の組を直に書いた問題
    role, kind = next((fit["role"], fit["kinds"][0])
                      for item in METRICS if item["value"] == metric
                      for fit in item["fits"]
                      if fit.get("recorded") is False)
    problem = example_problem("総菜を作る量")
    for key, value in ((f"{PART}.role", role),
                       (f"{PART}.target.kind", kind),
                       (f"{PART}.evaluation.metric", metric)):
        set_value(problem, key, value)
    messages = [item["message"] for item in check(problem)
                if item["id"] == f"{PART}.evaluation.metric"
                and item["level"] == "warning"]
    assert any(words in message for message in messages), messages
