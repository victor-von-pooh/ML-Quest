from functools import partial
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from ml_quest import (
    answer, attach_data, example_problem, make_project, recipe_from
)
from ml_quest.assembly import write_assembly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import (  # noqa: E402
    copy_inputs, fake_experiment, load_script, read_table
)
from test_trivial_skeleton import (  # noqa: E402
    TRAINING, read_outcomes, run_training, train_project, trained_model,
    write_inputs, write_members
)


def step(op: str, **params: Any) -> dict:
    """
    目的の列にかける前処理の手順を作る関数

    Parameters
    ----------
    op: str
        手順の名前 (ML-EDA)
    **params: Any
        手順の設定

    Returns
    ----------
    spec: dict
        レシピの手順
    """
    spec = {"op": op, "columns": ["churned"], **params}

    return spec


def condition(value: Any, compare: str = "==", **params: Any) -> dict:
    """
    目的の列を条件で作り替える手順を作る関数

    Parameters
    ----------
    value: Any
        比べる値
    compare: str = "=="
        比べ方
    **params: Any
        合う行と合わない行の値 (positive, negative. 省けば 1 と 0)

    Returns
    ----------
    spec: dict
        レシピの手順
    """
    spec = {"op": "condition", "column": "churned", "compare": compare,
            "value": value, **params}

    return spec


def gather(how: str) -> dict:
    """
    会員ごとに解約の列を集計する手順を作る関数

    Parameters
    ----------
    how: str
        集計の仕方

    Returns
    ----------
    spec: dict
        レシピの手順
    """
    spec = {"op": "aggregate_rows", "by": ["key"], "columns": ["churned"],
            "how": how}

    return spec


ENCODE, NAMED = step("label_encode"), {"positive": "要る", "negative": "不要"}

# 解約した会員としなかった会員の値, 当たりのクラスの答え, 前処理の手順, 当たり
# のクラスの番号, 推論パッケージの意思決定に書くクラス. 番号に変えるときの
# 番号は値の順 (継続が 0, 解約が 1)
READINGS = [
    (("解約", "継続"), "解約", (ENCODE,), 1, "1"),
    ((1, 2), "1", (ENCODE,), 0, "0"),
    ((1, 2), "2", (ENCODE,), 1, "1"),
    (("yes", "no"), "yes", (), 1, "yes"),
    ((1, 0), "1", (), 1, "1"),
    # 番号に変えた後の型の変換, 番号の形の文字, 逆の番号を付ける条件
    ((1, 2), "1", (ENCODE, step("cast", to="float")), 0, "0"),
    (("01", "02"), "01", (ENCODE,), 0, "0"),
    (("1.0", "2.0"), "2.0", (), 1, "2.0"),
    ((1, 2), "1", (condition(2),), 0, "0"),
]

# 解約した会員の 1 と, しなかった会員の 2 にかける手順. ML-EDA の手順のうち,
# 目的の列を消すもの (one_hot, drop_columns, datetime_parts) は, かけると
# データセットを作れない. 時刻の列が要る日付の抜けを埋める手順と, 行の値が
# 先の行の値になる手順 (lead) と, 標準化より前にしか置けない, 前後の行の値を並
# べる手順は, 下の test_untouched_steps で確かめる
NUMBER_STEPS = {
    "無し": [], "番号": [ENCODE], "番号を 2 回": [ENCODE, ENCODE],
    "番号と小数": [ENCODE, step("cast", to="float")],
    "番号と文字": [ENCODE, step("cast", to="str")],
    "番号 2 回の間に文字": [ENCODE, step("cast", to="str"), ENCODE],
    "番号 2 回の間に小数と文字": [ENCODE, step("cast", to="float"),
                                  step("cast", to="str"), ENCODE],
    "番号とカテゴリ": [ENCODE, step("cast", to="category")],
    "番号と日時": [ENCODE, step("cast", to="datetime")],
    "番号と小数と文字": [ENCODE, step("cast", to="float"),
                         step("cast", to="str")],
    "番号と表記": [ENCODE, step("cast", to="str"), step("normalize_text")],
    "文字と番号": [step("cast", to="str"), ENCODE],
    "小数": [step("cast", to="float")],
    "文字": [step("cast", to="str")],
    "条件 2 → 1": [condition(2)],
    "条件 1 → 0": [condition(1, positive=0, negative=1)],
    "条件 1 → 1": [condition(1)],
    "条件 1 より大きい": [condition(1, ">")],
    "条件で名前": [condition(2, **NAMED)],
    "番号と条件": [ENCODE, condition(0)],
    "条件と番号": [condition(2), ENCODE],
    "条件で名前と番号": [condition(2, **NAMED), ENCODE],
    "名前も書いた条件": [condition(2, name="churned")],
    "ほかの列と一緒の番号": [
        step("label_encode", columns=["months", "churned"]), condition(0)
    ],
    "番号の後にほかの列と一緒の小数": [ENCODE, step(
        "cast", to="float", columns=["months", "churned"]
    )],
    "ほかの列と一緒の最小と最大": [step("minmax",
                                        columns=["months", "churned"])],
    "最小と最大": [step("minmax")], "標準化": [step("standardize")],
    "対数": [step("log")], "切り詰め": [step("clip")],
    "番号と最小と最大": [ENCODE, step("minmax")],
    "最小と最大と番号": [step("minmax"), ENCODE],
    "欠損を埋める": [step("impute", strategy="most_frequent")],
    "欠損の行を除く": [step("drop_missing")],
    "重複を除く": [{"op": "drop_duplicates"}],
    "行を絞る": [{"op": "filter_rows", "column": "churned", "compare": "in",
                  "value": [1, 2]}],
    "過去の値": [step("lag", lags=[1])],
    "集計の最大": [{**gather("max"), "by": ["member_id"]}],
    "集計の合計": [{**gather("sum"), "by": ["member_id"]}],
}


def labeled_problem(
    root: Path, labels: tuple, positive: str,
    decision: Optional[dict] = None
) -> dict:
    """
    解約したかの値を書き換えた会員の表を入れ, 電話したかの列を今のやり方に
    した問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    labels: tuple
        解約した会員としなかった会員の値 (3 つなら, 問い合わせが 2 回と 3 回
        の会員が 2 つ目で, もっと少ない会員が 3 つ目)
    positive: str
        当たりのクラスの答え
    decision: Optional[dict] = None
        意思決定 (省けば見本のまま)

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    # 防げる損の列は, 損得を列の名前で書く問題で使う. 番号の形の文字は, CSV
    # では数になるので parquet に書く
    pd = pytest.importorskip("pandas")
    path = write_members(root, called=True)
    frame = pd.read_csv(path)
    frame["churned"] = [
        labels[0] if asked >= 4 else labels[1 if asked >= 2 else -1]
        for asked in frame["inquiries"]
    ]
    frame["save_value"] = 1000 + 100 * frame["months"]
    if str(labels[0])[:1].isdigit() and isinstance(labels[0], str):
        path = root / "members.parquet"
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)
    problem = attach_data(example_problem("解約の引き止め"), str(path),
                          copy_to=str(root / "copies"))
    for key, value in (("ml.parts.0.positive", positive),
                       ("action.current", {"type": "column",
                                           "column": "called"}),
                       ("ml.parts.0.evaluation.metric", "accuracy")):
        problem = answer(problem, key, value)
    if decision is not None:
        problem["action"]["decision"] = decision

    return problem


def described(run: Path) -> str:
    """
    見逃しと空振りの表の説明を読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    text: str
        evaluations/outcomes_test.json の説明
    """
    path = run / "evaluations" / "outcomes_test.json"
    text = json.loads(path.read_text(encoding="utf-8"))["description"]

    return text


@pytest.mark.parametrize("labels, positive, steps, number, label", READINGS)
def test_positive_is_written_value(
    tmp_path: Path, labels: tuple, positive: str, steps: tuple, number: int,
    label: str
) -> None:
    """
    当たりのクラスを, 前処理で値を書き換えて学習したデータセットでも, データ
    に書いてある値として読むことを確かめる関数

    見逃しと空振りの表, 損の差の表, 今のやり方, 推論パッケージの意思決定が
    全て同じクラスを当たりとする. 部品の組の雛形も同じ (PyTorch と段階の
    ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    labels: tuple
        解約した会員としなかった会員の値
    positive: str
        当たりのクラスの答え
    steps: tuple
        目的の列にかける前処理の手順
    number: int
        当たりのクラスの番号
    label: str
        推論パッケージの意思決定に書くクラス

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    import torch
    from ml_eda import load_dataset
    from ml_inference import load_bundle

    problem = labeled_problem(tmp_path, labels, positive)
    project = tmp_path / "project"
    run = train_project(problem, project, 0.25, ["trainer.epochs=2"],
                        steps=steps)

    # 正解が当たりのクラスかは, クラスの番号でなく問い合わせの回数 (4 回
    # 以上なら解約) で決める
    dataset = load_dataset(project / "outputs" / "dataset")
    x, _ = dataset.tensors("test")
    mean, sd = next(step for step in dataset.recipe["steps"] if step["op"]
                    == "standardize")["state"]["values"]["inquiries"]
    asked = torch.tensor(dataset.frames["test"]["inquiries"].to_numpy())
    churned = torch.round(asked * sd + mean) >= 4
    actual = churned if positive == str(labels[0]) else ~churned

    # 見逃しと空振りの表 (境目は 1500 / (24000 × 0.2))
    with torch.no_grad():
        output = trained_model(run)(x)
    chosen = torch.nn.Softmax(dim=1)(output)[:, number] > 0.3125
    outcomes = read_outcomes(run, "test")
    written = f"当たりのクラス ({positive}) "
    assert written in described(run)
    assert outcomes == {
        "rows": len(x), "hit": int((actual & chosen).sum()),
        "miss": int((actual & ~chosen).sum()),
        "false_alarm": int((~actual & chosen).sum()),
        "pass": int((~actual & ~chosen).sum()), "positive": positive,
        "threshold": 0.3125,
    }

    # いつも連絡する相手の得は, 当たりの行の数で決まる. 今のやり方は, 電話
    # した会員 (問い合わせが 3 回以上) を当たりのクラスに回したとみなす
    rows = read_table(run, "decision_test")
    assert rows[0]["trivial_value"] == pytest.approx(
        24000 * 0.2 * int(actual.sum()) - 1500 * len(x)
    )
    assert [row["trivial_kind"] for row in rows] == [
        "constant", "constant", "current"
    ]
    baseline = read_table(run, "baseline_test")[0]
    called = torch.round(asked * sd + mean) >= 3
    assert baseline["rows"] == len(x)
    assert baseline["accuracy_baseline"] == pytest.approx(
        float((called == actual).double().mean())
    )

    # 推論パッケージの意思決定は, 推論パッケージのクラスで書く
    decision = load_bundle(run / "inference").info["decision"]
    assert decision == {**problem["action"]["decision"], "positive": label,
                        "current": "called"}

    # 部品の組の雛形
    other = tmp_path / "assembly"
    write_assembly(problem, other, accept_errors=True)
    copy_inputs(project, other)
    script = (other / "train.py").read_text(encoding="utf-8")
    assert "decision=bundle_decision(dataset, DECISION)," in script
    module = load_script(other, f"positive_{tmp_path.name}")
    _, y_train = dataset.tensors("train")
    state = module.target_state(dataset, y_train, 2)
    caller = module.ModelCaller(trained_model(run), state, "cpu", 64)
    module.save_tables(fake_experiment(tmp_path / "run"), dataset, "test",
                       caller, state)
    assert read_table(tmp_path / "run", "outcomes_test") == [outcomes]
    assert written in described(tmp_path / "run")
    assert module.bundle_decision(dataset, module.DECISION) == decision


def test_column_costs_use_written_value(tmp_path: Path) -> None:
    """
    損得を列の名前で書いた問題でも, 番号に変えて学習したデータセットの
    当たりのクラスを, データに書いてある値として読むことを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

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
    from ml_eda import load_dataset

    problem = labeled_problem(tmp_path, (1, 2), "1", {
        "type": "triage", "miss_cost": "save_value", "false_alarm_cost": 2000
    })
    project = tmp_path / "project"
    run = train_project(problem, project, 0.25, ["trainer.epochs=2"],
                        steps=(ENCODE,))

    # いつも連絡する相手の損は, 解約しなかった会員 (値の 2, 番号の 1) の数
    # だけの空振り. 損得の列の値は全ての行で読める
    dataset = load_dataset(project / "outputs" / "dataset")
    _, y = dataset.tensors("test")
    assert dataset.info["classes"] == ["0", "1"]
    rows = read_table(run, "decision_test")
    assert [row["rows"] for row in rows] == [len(y)] * 4
    assert rows[0]["trivial_value"] == pytest.approx(
        2000 * int((y == 1).sum())
    )


def class_readings(
    root: Path, labels: tuple, steps: list, answers: tuple
) -> tuple[dict, dict, Any]:
    """
    前処理の手順をかけたデータセットを作り, 学習のスクリプトが答えごとに
    当たりとする会員の値を調べる関数

    Parameters
    ----------
    root: Path
        データとプロジェクトを置く場所
    labels: tuple
        会員の値 (labeled_problem)
    steps: list
        足す前処理の手順
    answers: tuple
        当たりのクラスの答え

    Returns
    ----------
    counted: dict
        答えごとの, 当たりのクラスになった会員の値の並び (決められなければ
        None)
    reasons: dict
        答えごとの, 決められない理由 (決まれば None)
    module: Any
        学習のスクリプトのモジュール
    """
    from ml_eda import load_data, load_dataset

    root.mkdir(parents=True, exist_ok=True)
    problem = labeled_problem(root, labels, answers[0])
    project = root / "project"
    write_inputs(problem, project, 0.25, 2, tuple(steps))
    dataset = load_dataset(project / "outputs" / "dataset")
    module = load_script(project, f"read_{abs(hash(str(root)))}")

    # データセットの行の会員の値は, 学習に使わない列の無いデータセットの
    # 代わりに, 標準化の前に戻した問い合わせの回数から決める
    pd = pytest.importorskip("pandas")
    every = pd.concat(dataset.frames.values())
    mean, sd = next(spec for spec in dataset.recipe["steps"] if spec["op"]
                    == "standardize")["state"]["values"]["inquiries"]
    values = [
        str(labels[0] if asked >= 4 else labels[1 if asked >= 2 else -1])
        for asked in (every["inquiries"] * sd + mean).round()
    ]
    numbers = pd.concat([
        pd.Series(dataset.tensors(split)[1].numpy()) for split in
        dataset.frames
    ]).tolist()

    counted, reasons = {}, {}
    for positive in answers:
        module.POSITIVE_CLASS = positive
        number, _, reasons[positive] = module.read_positive(dataset)
        counted[positive] = None if number is None else sorted({
            value for value, found in zip(values, numbers) if found == number
        })

    # 今のやり方との比べで, 元のデータの行をクラスの番号にした値も同じ
    load = recipe_from(problem)["load"]
    frame = load_data(load["path"], loader=load["loader"],
                      **(load["options"] or {})).frame
    module.TARGET = "churned"
    found = module.target_values(frame, dataset)
    pairs = set(zip(frame["churned"].map(str), found))
    assert pairs == set(zip(values, map(float, numbers)))

    return counted, reasons, module


@pytest.mark.parametrize("name", NUMBER_STEPS)
def test_every_step_reads_written_value(tmp_path: Path, name: str) -> None:
    """
    目的の列にどの種類の前処理の手順をかけても, 当たりのクラスの答えを
    データに書いてある値として読むことを確かめる関数 (PyTorch と段階の
    ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        手順の並びの名前

    Returns
    ----------
    None
    """
    for library in TRAINING:
        pytest.importorskip(library)
    counted, _, _ = class_readings(tmp_path, (1, 2), NUMBER_STEPS[name],
                                   ("1", "2"))
    assert counted == {"1": ["1"], "2": ["2"]}


# データの値の種類, 目的の列の手順, 答えごとの当たりのクラス (決めずに止める
# なら None), 1 人の会員の行の数 (省けば 1)
VALUE_CASES = {
    # 番号の形の文字. 01 と 1 は別の番号かもしれない
    "01": (("01", "02"), [], {"01": "01", "02": "02", "1": None}),
    "01 と番号": (("01", "02"), [ENCODE], {"01": "0", "02": "1", "1": None}),
    "1.0": (("1.0", "2.0"), [], {"1.0": "1.0", "1": "1.0", "2": "2.0"}),
    "1.0 と番号": (("1.0", "2.0"), [ENCODE],
                   {"1.0": "0", "1": "0", "2.0": "1"}),
    "全角": (("１", "２"), [ENCODE], {"１": "0", "1": "0", "２": "1"}),
    "全角と表記": (("１", "２"), [step("normalize_text"), ENCODE],
                   {"１": "0", "1": "0", "2": "1"}),
    "空白と表記": (("1 ", " 2"), [step("normalize_text"), ENCODE],
                   {"1": "0", "2": "1"}),
    "0.5": ((0.5, 1.5), [ENCODE], {"0.5": "0", "0.50": "0", "1": None}),
    "1 と 01": ((1, 2), [ENCODE], {"01": "0", "1.0": "0", "0": None}),
    "1 と 1.0": (("1", "1.0"), [], {"1": "1", "1.0": "1.0", "1.00": None}),
    # 文字と真偽値. 番号に変えた後の番号や, 真偽値の代わりの数では答えない
    "文字と番号": (("解約", "継続"), [ENCODE],
                   {"解約": "1", "継続": "0", "1": None, "0": None}),
    "真偽値": ((True, False), [], {"True": "True", "1": None}),
    "真偽値と番号": ((True, False), [ENCODE], {"True": "1", "1": None}),
    # 書き方をそろえた後の値で答えてもよい
    "表記": (("Yes", "No"), [step("normalize_text", lowercase=True)],
             {"Yes": "yes", "yes": "yes", "No": "no"}),
    "表記と番号": (("Yes", "No"), [step("normalize_text", lowercase=True),
                                  ENCODE], {"Yes": "1", "yes": "1"}),
    # 条件で付けた名前と, データに書いてある値のどちらで答えてもよい
    "条件の数": (("解約", "継続"), [condition("解約")],
                 {"解約": "1", "1": "1", "継続": "0", "0": "0"}),
    "条件の名前": ((1, 2), [condition(2, **NAMED), ENCODE],
                   {"2": "1", "要る": "1", "1": "0", "不要": "0"}),
    # 3 種類の値. まとめた側は決めない
    "3 種類": ((1, 2, 3), [ENCODE], {"1": "0", "3": "2"}),
    "3 種類と条件": ((1, 2, 3), [condition(2)],
                     {"2": "1", "1": None, "3": None, "0": "0"}),
    "3 種類と逆の番号の条件": ((1, 2, 3), [
        condition(1, positive=0, negative=1)
    ], {"1": None, "2": None}),
    "3 種類と同じ数の条件": ((1, 2, 3), [condition(1)],
                             {"1": "1", "2": None}),
    # 欠損の行は, 前処理の前に除かれる
    "欠損": ((1, 2, None), [step("cast", to="int"), condition(2)],
             {"1": "0", "2": "1"}),
    "欠損を埋める": ((1, 2, None), [
        step("impute", strategy="constant", value=0), condition(1)
    ], {"1": "1", "2": "0"}),
    # 四分位数で切り詰めて, 1 が 2 と同じ値になる場合
    "まとめた切り詰め": ((1, 2, 9, 9, 9, 9), [step("clip", factor=0)],
                         {"9": "9", "1": None, "2": None}),
    # 条件に合う行が無ければ, 合う行の値のクラスも無い
    "合う行が無い条件": ((1, 2), [condition(3, **NAMED)],
                         {"要る": None, "不要": "不要", "1": None}),
    "3 種類と終わりの値の条件": ((1, 2, 3), [condition(3)],
                                 {"3": "1", "0": "0", "1": None, "2": None}),
    # 種類の多い値を条件で分けたら, 条件で付けた値として読む
    "11 種類と条件": (tuple(range(1, 12)), [condition(8, ">=")],
                      {"1": "1", "0": "0", "8": None, "3": None}),
    "11 種類と条件と番号": (tuple(range(1, 12)), [
        condition(8, ">=", positive=0, negative=1), ENCODE
    ], {"1": "1", "0": "0"}),
    "10 種類と条件": (tuple(range(1, 11)), [condition(8, ">=")],
                      {"1": None, "0": "0"}),
    "1 種類だけを分けた条件": (tuple(range(12)), [condition(0)],
                               {"1": "1", "0": None}),
    "1 種類だけが残る条件": (tuple(range(1, 13)), [condition(2, ">=")],
                             {"1": "1", "0": "0"}),
    "1 種類だけが残る逆の条件": (tuple(range(1, 13)), [
        condition(1, positive=0, negative=1)
    ], {"1": None, "0": "0"}),
    "2 種類の行を選んだ条件": (tuple(range(1, 13)), [
        {"op": "filter_rows", "column": "churned", "compare": "<=",
         "value": 2}, condition(2)
    ], {"1": "1", "0": "0"}),
    # 答えの文字のままの値がデータにあれば, 書き方の違う条件の値 (1) とは
    # 読まない
    "0 で始まる番号と条件": (tuple(f"{k:02}" for k in range(1, 13)), [
        condition(["05", "06"], "in")
    ], {"01": None, "05": None, "1": "1", "0": "0"}),
    "0 で始まる番号の 1 種類の条件": (tuple(
        f"{k:02}" for k in range(1, 13)
    ), [condition("05")], {"01": None, "05": "1", "1": "1"}),
    "小数の文字と条件": (tuple(f"{k}.0" for k in range(1, 13)), [
        condition("5.0")
    ], {"1.0": None, "5.0": "1", "1": "1"}),
    "少ない 0 で始まる番号と条件": (("01", "02", "03"), [condition("03")],
                                    {"01": None, "03": "1", "1": "1"}),
    # 集計した後も, 答えの行のあるまとまりだけのクラスなら, 止めない
    "印が 1 つまでの合計": ((0, 1, 0, 0), [gather("sum")],
                            {"1": "1", "0": "0"}, 2),
    "印が 2 つある合計": ((0, 1, 0, 0, 1, 1), [gather("sum")],
                          {"1": None, "0": "0", "2": None}, 2),
    "同じ印の平均": ((1, 1, 0, 0), [gather("mean"), ENCODE],
                     {"1": "1", "0": "0"}, 2),
    "混ざる値の合計": ((1, 1, 1, 2, 2, 2), [gather("sum")],
                       {"1": None, "2": None}, 2),
    "混ざる値の最大": ((1, 1, 1, 2, 2, 2), [gather("max")],
                       {"1": "1", "2": "2"}, 2),
    "最大と条件": ((3, 3, 2, 1, 1, 1), [gather("max"), condition(3)],
                   {"1": None, "3": "1", "0": "0"}, 2),
    "型を変えた合計": ((0, 1, 0, 0, 1, 1), [
        gather("sum"), step("cast", to="float")
    ], {"1": None, "0": "0"}, 2),
    "印の行の数": ((0, 0, 0, None, 1, 1), [gather("count")],
                   {"0": None, "1": None}, 2),
    "間の値のある合計": ((0, 1, 0, 0, 0, 2, 1, 2), [gather("sum")],
                         {"1": None, "2": None, "0": "0"}, 2),
    "0 だけのまとまりが無い合計": ((0, 1, 1, 1, 2, 2, 0, 2), [
        gather("sum")
    ], {"1": None, "2": None}, 2),
    "数の文字の行の数": (("1", None, "1", "0", "0", "0"), [
        gather("count")
    ], {"1": None}, 2),
    "合計 1 以上": ((0, 1, 0, 0, 1, 1), [gather("sum"), condition(1, ">=")],
                    {"1": "1", "0": "0"}, 2),
    "合計 2 以上": ((0, 1, 0, 0, 1, 1), [gather("sum"), condition(2, ">=")],
                    {"1": "1", "0": "0"}, 2),
    "合計 2 以上を 0": ((0, 1, 0, 0, 1, 1), [
        gather("sum"), condition(2, ">=", positive=0, negative=1)
    ], {"1": None, "0": None}, 2),
    "種類の多い合計と条件": ((0, 1, *(k // 2 for k in range(20))), [
        gather("sum"), condition(10, ">=")
    ], {"1": "1", "0": "0"}, 2),
    "種類の多い値の合計と条件": (tuple(range(1, 13)), [
        gather("sum"), condition(10, ">=")
    ], {"1": "1", "0": "0"}, 2),
    "種類の多い値の行の数と条件": ((1, None, *range(2, 12), 12, None), [
        gather("count"), condition(2, ">=")
    ], {"1": "1", "0": "0"}, 2),
    "種類の多い文字の行の数と条件": (("A", None, *"BCDEFGHIJKLM"), [
        gather("count"), condition(2, ">=")
    ], {"1": "1", "0": "0"}, 2),
    "値の無いまとまりのある行の数と条件": (("A", None, None, None, "B", "B"), [
        gather("count"), condition(0)
    ], {"1": "1", "0": "0"}, 2),
    "文字の行の数": (("解約", "継続", "解約", None), [gather("count")],
                     {"解約": None, "継続": None, "1": None}, 2),
}


@pytest.fixture(scope="module")
def script(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """
    分類の雛形の学習のスクリプトを読む fixture (PyTorch と段階のライブラリ
    が無ければ飛ばす)

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作る口

    Returns
    ----------
    module: Any
        学習のスクリプトのモジュール
    """
    for name in TRAINING:
        pytest.importorskip(name)
    root = tmp_path_factory.mktemp("script")
    make_project(example_problem("解約の引き止め"), root, accept_errors=True)
    module = load_script(root, "positive_script")

    return module


def export_values(
    script: Any, root: Path, values: tuple, steps: list, size: int = 1
) -> Any:
    """
    値の種類を繰り返す表のデータセットを作り, 学習のスクリプトがその表を元の
    データとして読むようにする関数

    Parameters
    ----------
    script: Any
        学習のスクリプトのモジュール
    root: Path
        データとデータセットを置く場所
    values: tuple
        目的の列の値の種類
    steps: list
        目的の列の手順
    size: int = 1
        1 人の会員の行の数

    Returns
    ----------
    dataset: Any
        ML-EDA のデータセット
    """
    import pandas as pd
    from ml_eda import export_dataset, load_data, load_dataset

    (root / "data").mkdir()
    rows = 20 * len(values)
    pd.DataFrame({
        "key": [index // size for index in range(rows)],
        "x": [index % 10 for index in range(rows)],
        "churned": list(values) * 20,
    }).to_parquet(root / "data" / "members.parquet", index=False)
    data = load_data(root / "data" / "members.parquet")
    recipe = {"format_version": 1, "target": "churned",
              "task": "classification", "steps": steps,
              "split": {"method": "random", "valid": 0.2, "test": 0.2,
                        "seed": 0}}
    export_dataset(data, recipe, root / "dataset")
    script.PROJECT_DIR = root
    script.TARGET_DATA = {"file": "data/members.parquet", "loader": None,
                          "options": {}}
    dataset = load_dataset(root / "dataset")

    return dataset


@pytest.mark.parametrize("name", VALUE_CASES)
def test_positive_by_values(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """
    当たりのクラスの答えを, データに書いてある値か条件の手順で付けた名前と
    して読み, どのクラスか決められなければ番号を返さないことを確かめる関数

    Parameters
    ----------
    script: Any
        学習のスクリプトのモジュール
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        答えを差し替える fixture
    name: str
        値と手順の名前 (VALUE_CASES)

    Returns
    ----------
    None
    """
    values, steps, expected, *size = VALUE_CASES[name]
    dataset = export_values(script, tmp_path, values, steps, *size)
    classes, found = script.class_names(dataset.info["classes"]), {}
    for positive in expected:
        monkeypatch.setattr(script, "POSITIVE_CLASS", positive)
        number, value, reason = script.read_positive(dataset)
        assert (number is None) == (value is None) == (reason is not None)
        found[positive] = None if number is None else classes[number]
        pair = None if len(classes) != 2 else number
        assert script.positive_number(dataset) == pair

        # 推論パッケージの意思決定は, クラスの数に関わらず同じクラス
        written = script.bundle_decision(dataset, {"positive": positive})
        assert written == {"positive": positive if number is None else
                           str(dataset.info["classes"][number])}
    assert found == expected

    # 当たりのクラスを答えていなければ, 決めるものが無い
    monkeypatch.setattr(script, "POSITIVE_CLASS", None)
    assert script.read_positive(dataset) == (None, None, None)


def test_untouched_steps(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    先の行の値にする手順, 前の行の値を並べる手順, 記録の無い日を 0 で埋める手
    順でも, データに書いてある値として読むことを確かめる関数

    Parameters
    ----------
    script: Any
        学習のスクリプトのモジュール
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        答えを差し替える fixture

    Returns
    ----------
    None
    """
    from ml_eda.recipe import STEPS

    assert set(script.UNTOUCHED_STEPS + script.SPELLING_STEPS) <= set(STEPS)
    for number, moved in enumerate((
        {"op": "lead", "horizon": 1}, step("neighbor_rows", offsets=[-1])
    )):
        root = tmp_path / str(number)
        root.mkdir()
        dataset = export_values(script, root, (1, 2), [moved, ENCODE])
        for positive, place in (("1", 0), ("2", 1)):
            monkeypatch.setattr(script, "POSITIVE_CLASS", positive)
            assert script.read_positive(dataset) == (place, positive, None)

    # 埋めた 0 も, 条件に合わない側にまとまった値の 1 つ
    steps = [{"op": "fill_dates", "time": "day", "columns": ["churned"]},
             condition(1)]
    for fills, found in ((steps, None), (steps[1:], 0)):
        dataset = SimpleNamespace(
            path=str(fills), target="churned", recipe={"steps": fills},
            info={"classes": [0, 1]}
        )
        monkeypatch.setattr(script, "POSITIVE_CLASS", "2")
        assert script.read_positive(dataset)[0] == found


@pytest.mark.parametrize("steps, positive, number", [
    ([ENCODE], "1", 0), ([ENCODE, step("cast", to="float")], "2", 1),
    ([step("cast", to="str"), ENCODE], "2", 1), ([], "2", 1),
    ([condition(2)], "1", None), ([condition(2)], "2", None),
    ([condition(2, **NAMED)], "要る", 1), ([condition(2, **NAMED)], "2", None),
])
@pytest.mark.parametrize("changed", ["無い", "別の値", "読めない"])
def test_positive_without_data(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: list,
    positive: str, number: Optional[int], changed: str
) -> None:
    """
    元のデータがプロジェクトに無いか, データセットを作ったときと違えば,
    データセットに残っている値だけで決めることを確かめる関数

    Parameters
    ----------
    script: Any
        学習のスクリプトのモジュール
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        答えと元のデータを差し替える fixture
    steps: list
        目的の列の手順
    positive: str
        当たりのクラスの答え
    number: Optional[int]
        当たりのクラスの番号 (決められなければ None)
    changed: str
        元のデータがどう変わったか

    Returns
    ----------
    None
    """
    import pandas as pd

    dataset = export_values(script, tmp_path, (1, 2), steps)
    path = tmp_path / "data" / "members.parquet"
    if changed == "無い":
        monkeypatch.setattr(script, "TARGET_DATA", None)
    elif changed == "別の値":
        pd.DataFrame({"churned": ["8", "9"]}).to_parquet(path, index=False)
    else:
        path.write_bytes(b"x")
    monkeypatch.setattr(script, "POSITIVE_CLASS", positive)
    found = script.read_positive(dataset)
    assert found[0] == number
    if number is None:
        assert "元のデータが無いか" in found[2] or "作った値なのか" in found[2]


def test_value_without_class(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データに書いてあっても, データセットのクラスに無い値は選べないことを
    確かめる関数

    Parameters
    ----------
    script: Any
        学習のスクリプトのモジュール
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        答えを差し替える fixture

    Returns
    ----------
    None
    """
    import pandas as pd

    dataset = export_values(script, tmp_path, (1, 2), [
        step("cast", to="str"), ENCODE
    ])
    pd.DataFrame({"churned": [1, 2, 3]}).to_parquet(
        tmp_path / "data" / "members.parquet", index=False
    )
    for positive, number in (("2", 1), ("3", None)):
        monkeypatch.setattr(script, "POSITIVE_CLASS", positive)
        found = script.read_positive(dataset)
        assert found[0] == number
    assert "選べる値 (1, 2) に直し" in found[2]


# データの値の種類, 当たりのクラスの答え, 止まるときの文
BY_NAME = ("データの分析の段階で, 条件に合う行の値と合わない行の値を「要る」と"
           "「不要」のような名前にし, データセットを書き出し直してください. "
           "問題の設定の当たりのクラスも, 当たりにする方の名前に直し, 学習の"
           "プロジェクトを書き出し直してください")
EXPORT = "学習のプロジェクトを書き出し直してください"
READ_BOTH = ("が, データの目的変数 churned に書いてある値なのか, 前処理の"
             "「条件で列を作る」で付けた値なのかを決められません. ")
MERGED = ("は, 前処理の「条件で列を作る」で, ほかの値と同じクラスになって"
          "います. ")
CHANGED = ("が, どのクラスになったかを決められません. 前処理の「{}」が, 目的"
           "変数 churned の値を作り替えています. データの分析の段階で, 「{}」")
ABSENT = "が, データの目的変数 churned の値にありません. "
GATHERED = CHANGED.format(*["行の集計"] * 2) + (
    "の前に, 元のデータの目的変数を, 当たりの行は 1, ほかの行は 0 の数にし, "
    "集計の仕方を最大 (max) にし, データセットを書き出し直してください. 問題"
    f"の設定の当たりのクラスも「1」に直し, {EXPORT}"
)
REASONS = [
    ("文字と番号", "1", f"{ABSENT}問題の設定の当たりのクラスを, 選べる値 "
     f"(継続, 解約) に直し, {EXPORT}"),
    # 2 つの読み方があれば, それぞれの行と, その行を選ぶ答え方を言う
    ("3 種類と終わりの値の条件", "1", f"{READ_BOTH}書いてある値なら, 元の値が"
     " 1, 2 の行が当たりです. 付けた値なら, 元の値が 3 の行が当たりです. 問題"
     "の設定の当たりのクラスを, 元の値が 1, 2 の行を当たりにするなら「0」, 元"
     f"の値が 3 の行を当たりにするなら「3」に直し, {EXPORT}"),
    ("10 種類と条件", "1", f"{READ_BOTH}書いてある値なら, 元の値が 1, 2, 3, "
     "4, 5 などの行が当たりです. 付けた値なら, 元の値が 8, 9, 10 の行が当たり"
     "です. 問題の設定の当たりのクラスを, 元の値が 1, 2, 3, 4, 5 などの行を"
     f"当たりにするなら「0」に直し, {EXPORT}. 元の値が 8, 9, 10 の行を当たり"
     f"にするなら, {BY_NAME}"),
    ("最大と条件", "1", f"{READ_BOTH}書いてある値なら, 集計した後の値が 1, 2 "
     "の行が当たりです. 付けた値なら, 集計した後の値が 3 の行が当たりです. "
     "問題の設定の当たりのクラスを, 集計した後の値が 3 の行を当たりにするなら"
     "「3」, 集計した後の値が 1, 2 の行を当たりにするなら「0」に直し, "
     f"{EXPORT}"),
    # まとまった値で答えたときも, どの行を選ぶ答えかを言う
    ("11 種類と条件", "8", f"{MERGED}問題の設定の当たりのクラスを, 元の値が "
     "1, 2, 3, 4, 5 などの行を当たりにするなら「0」, 元の値が 8, 9, 10, 11 の"
     f"行を当たりにするなら「1」に直し, {EXPORT}"),
    ("条件の名前", "3", f"{ABSENT}問題の設定の当たりのクラスを, 元の値が 1 の"
     "行を当たりにするなら「不要」, 元の値が 2 の行を当たりにするなら「要る」"
     f"に直し, {EXPORT}"),
    ("合う行が無い条件", "要る", f"{ABSENT}問題の設定の当たりのクラスを, 元の"
     f"値が 1, 2 の行を当たりにするなら「不要」に直し, {EXPORT}"),
    # 勧めるのは, ほかの値の混ざらないクラスになった値だけ
    ("まとめた切り詰め", "35", f"{ABSENT}問題の設定の当たりのクラスを, 選べる"
     f"値 (9) に直し, {EXPORT}"),
    # 選んだ値と違うクラスの値は勧めない
    ("まとめた切り詰め", "1", CHANGED.format(*["外れ値の切り詰め"] * 2)
     + "から目的変数を外し, データセットを書き出し直してください"),
    ("印が 2 つある合計", "1", CHANGED.format(*["行の集計"] * 2)
     + "の集計の仕方を最大 (max) にし, データセットを書き出し直してください"),
    ("混ざる値の合計", "1", CHANGED.format(*["行の集計"] * 2)
     + "の集計の仕方を最小 (min) にし, データセットを書き出し直してください"),
    ("型を変えた合計", "1", CHANGED.format(*["行の集計"] * 2)
     + "の集計の仕方を最大 (max) にし, データセットを書き出し直してください"),
    ("印の行の数", "0", CHANGED.format(*["行の集計"] * 2)
     + "の集計の仕方を, 0 だけのまとまりを当たりにするなら最大 (max), 0 が "
     "1 つでもあるまとまりを当たりにするなら最小 (min) にし, データセットを"
     "書き出し直してください"),
    # 0 と 1 の両方があるまとまりの最小は 0 なので, 最小は勧めない
    ("0 だけのまとまりが無い合計", "1", GATHERED),
    ("0 だけのまとまりが無い合計", "2", CHANGED.format(*["行の集計"] * 2)
     + "の集計の仕方を最大 (max) にし, データセットを書き出し直してください"),
    ("数の文字の行の数", "1", GATHERED),
    ("0 で始まる番号と条件", "01", f"{MERGED}問題の設定の当たりのクラスを, 元"
     "の値が 01, 02, 03, 04, 07 などの行を当たりにするなら「0」, 元の値が 05,"
     f" 06 の行を当たりにするなら「1」に直し, {EXPORT}"),
    ("間の値のある合計", "1", GATHERED),
    ("印が 2 つある合計", "2", f"{ABSENT}前処理の「行の集計」が, 目的変数 "
     "churned の値を作り替えています. データの分析の段階で, 「条件で列を作る」"
     "を足して, 当たりにする行の値を「要る」, ほかの行の値を「不要」のような"
     "名前にし, データセットを書き出し直してください. 問題の設定の当たりの"
     f"クラスも, 当たりにする方の名前に直し, {EXPORT}"),
    ("合計 2 以上を 0", "1", "が, 前処理の「条件で列を作る」でどのクラスに"
     "なったかを決められません (行の集計でまとめた後の値で分けているので, "
     f"この値の行のあるまとまりが, どちらのクラスにもあります). {BY_NAME}"),
]


@pytest.mark.parametrize("name, positive, told", REASONS)
def test_positive_reasons(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
    positive: str, told: str
) -> None:
    """
    当たりのクラスを決められないときの文が, 理由と, 選んだ行を数えられる
    直し方を言うことを確かめる関数

    Parameters
    ----------
    script: Any
        学習のスクリプトのモジュール
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        答えを差し替える fixture
    name: str
        値と手順の名前 (VALUE_CASES)
    positive: str
        当たりのクラスの答え
    told: str
        答えの後に続く文

    Returns
    ----------
    None
    """
    values, steps, _, *size = VALUE_CASES[name]
    dataset = export_values(script, tmp_path, values, steps, *size)
    monkeypatch.setattr(script, "POSITIVE_CLASS", positive)
    reason = script.read_positive(dataset)[2]
    assert reason == f"当たりのクラス「{positive}」{told}"


def noted(asked: list[str], function: Any, *values: Any) -> Any:
    """
    呼ばれたことを書き留めてから, 元の関数を呼ぶ関数

    Parameters
    ----------
    asked: list[str]
        呼ばれた関数の名前を足す並び
    function: Any
        元の関数
    *values: Any
        元の関数の引数

    Returns
    ----------
    result: Any
        元の関数の結果
    """
    asked.append(function.__name__)
    result = function(*values)

    return result


def test_many_values(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    種類の多さを ML-EDA が整数の列をカテゴリとみなす上限で見分け, 種類が
    増えても, 答えの読み方を値の種類の数だけ繰り返さないことを確かめる関数

    Parameters
    ----------
    script: Any
        学習のスクリプトのモジュール
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        答えと, 読み方の関数を差し替える fixture

    Returns
    ----------
    None
    """
    from ml_eda.profile import CATEGORY_LIMIT

    assert script.CLASS_KINDS == CATEGORY_LIMIT
    dataset = export_values(script, tmp_path, tuple(range(2000)), [
        condition(1500, ">=")
    ])
    (tmp_path / "gathered").mkdir()
    gathered = export_values(script, tmp_path / "gathered", tuple(
        range(2000)
    ), [gather("sum"), condition(1500, ">=")], 2)
    asked: list[str] = []
    for name in ("positive_label", "shaped_values"):
        monkeypatch.setattr(script, name, partial(
            noted, asked, getattr(script, name)
        ))
    for data, root in ((dataset, tmp_path), (gathered, gathered.path.parent)):
        script.PROJECT_DIR = root
        for positive, number in (("1", 1), ("0", 0), ("1700", None)):
            monkeypatch.setattr(script, "POSITIVE_CLASS", positive)
            assert script.read_positive(data)[0] == number
    assert len(asked) < 25


def test_training_stops_before_run(tmp_path: Path) -> None:
    """
    当たりのクラスを決められなければ, 実験を始める前に理由を言って止まり,
    実験の出力先を作らないことを確かめる関数 (PyTorch と段階のライブラリが
    無ければ飛ばす)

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
    problem = labeled_problem(tmp_path, ("解約", "継続"), "1")
    projects = [tmp_path / "columns", tmp_path / "parts"]
    write_inputs(problem, projects[0], 0.25, steps=(ENCODE,))
    write_assembly(problem, projects[1], accept_errors=True)
    copy_inputs(projects[0], projects[1])
    for project in projects:
        done = run_training(project, ["trainer.epochs=1"])
        assert done.returncode == 1, done.stderr[-2000:]
        assert "当たりのクラス「1」が, データの目的変数 churned の値に" in (
            done.stdout
        )
        assert "Traceback" not in done.stderr
        assert [path.name for path in (project / "outputs").iterdir()] == [
            "dataset"
        ]
