import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Optional

import pytest

from ml_quest import answer, attach_data, example_problem, make_project
from ml_quest.assembly import write_assembly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import (  # noqa: E402
    copy_inputs, fake_experiment, load_script, read_table
)
from test_trivial_skeleton import (  # noqa: E402
    TRAINING, read_outcomes, train_project, trained_model, write_members
)

# 解約した会員としなかった会員の値, 当たりのクラスの答え, 番号に変えて学習
# するか, 当たりのクラスの番号, 推論パッケージの意思決定に書くクラス.
# 番号は値の文字の順 (継続が 0, 解約が 1)
READINGS = [
    (("解約", "継続"), "解約", True, 1, "1"),
    ((1, 2), "1", True, 0, "0"),
    ((1, 2), "2", True, 1, "1"),
    (("解約", "継続"), "0", True, 0, "0"),
    (("yes", "no"), "yes", False, 1, "yes"),
    ((1, 0), "1", False, 1, "1"),
]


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
        解約した会員としなかった会員の値
    positive: str
        当たりのクラスの答え
    decision: Optional[dict] = None
        意思決定 (省けば見本のまま)

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    # 防げる損の列は, 損得を列の名前で書く問題で使う
    pd = pytest.importorskip("pandas")
    path = write_members(root, called=True)
    frame = pd.read_csv(path)
    frame["churned"] = frame["churned"].map(dict(zip(("yes", "no"), labels)))
    frame["save_value"] = 1000 + 100 * frame["months"]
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


@pytest.mark.parametrize("labels, positive, encoded, number, label", READINGS)
def test_positive_is_written_value(
    tmp_path: Path, labels: tuple, positive: str, encoded: bool, number: int,
    label: str
) -> None:
    """
    当たりのクラスを, 番号に変えて学習したデータセットでもデータに書いて
    ある値として読み, 値に無いときだけ番号として読むことを確かめる関数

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
    encoded: bool
        目的の列を番号に変えてから学習するか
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
                        encoded=encoded)

    # 正解が当たりのクラスかは, クラスの番号でなく問い合わせの回数 (4 回
    # 以上なら解約) で決める
    dataset = load_dataset(project / "outputs" / "dataset")
    x, _ = dataset.tensors("test")
    mean, sd = next(step for step in dataset.recipe["steps"] if step["op"]
                    == "standardize")["state"]["values"]["inquiries"]
    asked = torch.tensor(dataset.frames["test"]["inquiries"].to_numpy())
    churned = torch.round(asked * sd + mean) >= 4
    named = {str(labels[0]): True, str(labels[1]): False}
    hit = named.get(positive, labels[number] == "継続")
    actual = churned if hit else ~churned

    # 見逃しと空振りの表 (境目は 1500 / (24000 × 0.2))
    with torch.no_grad():
        output = trained_model(run)(x)
    chosen = torch.nn.Softmax(dim=1)(output)[:, number] > 0.3125
    outcomes = read_outcomes(run, "test")
    written = f"当たりのクラス ({positive if positive in named else '継続'}) "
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
                        encoded=True)

    # いつも連絡する相手の損は, 解約しなかった会員 (値の 2, 番号の 1) の数
    # だけの空振り. 損得の列の値は全ての行で読める
    dataset = load_dataset(project / "outputs" / "dataset")
    _, y = dataset.tensors("test")
    assert dataset.info["classes"] == ["0", "1"]
    rows = read_table(run, "decision_test")
    assert [row["rows"] for row in rows] == [len(y)] * 3
    assert rows[0]["trivial_value"] == pytest.approx(
        2000 * int((y == 1).sum())
    )


@pytest.mark.parametrize("steps, names", [
    # 番号に変える手順だけ (1 や 1.0 は同じ文字. 値の無い番号はそのまま)
    ([("label_encode", ["churned"], ["1", "2"])], ["1", "2", "-1"]),
    # 別の列を番号に変えた手順と, 目的の列を書き換えない手順
    ([("label_encode", ["plan"], ["a", "b"])], ["0", "1", "-1"]),
    ([("label_encode", ["churned"], ["1", "2"]),
      ("standardize", ["churned"], [])], ["1", "2", "-1"]),
    # 番号に変えた後に書き換えた値は, 元に戻せない
    ([("label_encode", ["churned"], ["1", "2"]),
      ("cast", ["churned"], [])], ["0", "1", "-1"]),
    ([("label_encode", ["churned"], ["1", "2"]),
      ("condition", ["churned"], [])], ["0", "1", "-1"]),
    # 書き換えた後に番号に変えたら, 書き換えた値まで戻す
    ([("condition", ["churned"], []),
      ("label_encode", ["churned"], ["0", "1"])], ["0", "1", "-1"]),
    # 番号に変える手順が 2 回
    ([("label_encode", ["churned"], ["b", "a"]),
      ("label_encode", ["churned"], ["1", "0"])], ["a", "b", "-1"]),
])
def test_written_names(tmp_path: Path, steps: list, names: list) -> None:
    """
    データセットのクラスを, 番号に変える手順の間だけ元の値に戻すことを
    確かめる関数 (学習のスクリプトを読むので, PyTorch と段階のライブラリが
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list
        前処理の手順 (名前, 列, 番号に変える前の値)
    names: list
        クラスの名前

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    make_project(example_problem("解約の引き止め"), tmp_path,
                 accept_errors=True)
    module = load_script(tmp_path, f"names_{tmp_path.name}")
    recipe = {"steps": [
        {"op": op, "column": columns[0],
         "state": {"columns": columns, "categories": {columns[0]: values}}}
        for op, columns, values in steps
    ]}
    dataset = SimpleNamespace(target="churned", recipe=recipe,
                              info={"classes": [0, 1, -1]})
    assert module.written_names(dataset) == names
