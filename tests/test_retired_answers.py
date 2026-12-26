import copy
from pathlib import Path

import yaml

from ml_quest import (
    QUESTIONS, answer, answer_version, check, dataset_answer_version,
    describe, example_problem, handoff, load_problem, model_answer_version,
    questions, save_problem, upgrade_problem
)
from ml_quest.problem import RETIRED_KEYS, RETIRED_PART_KEYS, get_value
from test_apply import umbrella_triage
from test_policy import policy_problem

# 問いを無くした答え (保存済みのファイルに残っている値)
RETIRED = {
    "ml.reason": "品と日による売れ方の違いが大きい",
    "data.missing": ["天気予報の記録"],
    "verification.method": "both",
    "verification.backtest": "過去 3 か月",
    "verification.holdout": "部屋 3 つ",
    "verification.trial": "1 店で 4 週間",
    "operation.review": "月に 1 回",
    "operation.approver": "本部",
    "operation.stop": "損が悪い月が 2 回続いたら止める",
    "operation.remeasure": "月に 1 回",
}

# 問いを無くした, 段の中の答え
RETIRED_IN_PART = {
    "item": "店, 品, 日ごとの 1 行",
    "evaluation.link": "誤差が小さいほど損が減る",
    "data.missing": ["天気予報の記録"],
}


def put(node: dict, key: str, value: object) -> None:
    """
    辞書に, 点でつないだ場所で値を入れる関数 (答えの形を確かめずに,
    保存済みのファイルの中身を作るため)

    Parameters
    ----------
    node: dict
        入れる先の辞書 (書き換える)
    key: str
        項目の場所
    value: object
        値

    Returns
    ----------
    None
    """
    # 途中の辞書は無ければ作る
    names = key.split(".")
    for name in names[:-1]:
        node = node.setdefault(name, {})
    node[names[-1]] = value


def with_retired(problem: dict) -> dict:
    """
    問いを無くした答えを足した, 保存済みのファイルの中身を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)

    Returns
    ----------
    old: dict
        問題の上と, 全ての段の中に問いを無くした答えを足した問題の設定
    """
    # 問題の上と段の中
    old = copy.deepcopy(problem)
    for key, value in RETIRED.items():
        put(old, key, value)
    for part in old["ml"]["parts"]:
        for key, value in RETIRED_IN_PART.items():
            put(part, key, value)

    return old


def test_retired_questions_are_gone() -> None:
    """
    問いを無くした答えの問いが問いの並びに無く, 理由は使わないと
    答えたときだけ問うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 問いの並び
    ids = {question["id"] for question in QUESTIONS}
    for key in ("data.missing", "verification.method",
                "verification.backtest", "verification.holdout",
                "verification.trial", "operation.review",
                "operation.approver", "operation.stop",
                "operation.remeasure", "ml.parts.0.item",
                "ml.parts.0.evaluation.link"):
        assert key not in ids, key
    assert {"ml.reason", "verification.success",
            "ml.parts.0.policy.approver"} <= ids

    # 9 の節は成功の基準だけ, 10 の節は使い始めた後の保ち方と方策の承認
    assert [question["id"] for question in QUESTIONS
            if question["section"] == 9] == ["verification.success"]
    assert [question["id"] for question in QUESTIONS
            if question["section"] == 10] == ["ml.upkeep",
                                              "ml.parts.0.policy.approver"]

    # 理由は使わないと答えたときだけ問い, 要約の文に出る
    applies = {item["id"]: item["applies"]
               for item in questions(example_problem("総菜を作る量"))}
    assert applies["ml.reason"] is False
    exit_only = example_problem("問い合わせの振り分け (機械学習なし)")
    applies = {item["id"]: item["applies"] for item in questions(exit_only)}
    assert applies["ml.reason"] is True
    assert any(text.startswith("機械学習は使わない: 種類を選ぶ欄")
               for text in describe(exit_only))


def test_old_file_drops_retired_answers(tmp_path: Path) -> None:
    """
    問いを無くした答えを持つバージョン 2 と 3 のファイルを読むと, その答えを
    捨てて開け, 保存し直すとファイルからも消えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 段が 1 つのバージョン 2 と 3, 段が 2 つのバージョン 3
    single = example_problem("総菜を作る量")
    for name, problem, version in [("v2", single, 2), ("v3", single, 3),
                                   ("chained", umbrella_triage(), 3)]:
        old = {**with_retired(problem), "format_version": version}
        path = tmp_path / name / "problem.yaml"
        path.parent.mkdir()
        path.write_text(yaml.safe_dump(old, allow_unicode=True),
                        encoding="utf-8")
        loaded = load_problem(path)
        assert loaded["format_version"] == 3
        for key in RETIRED_KEYS:
            assert get_value(loaded, key) is None, (name, key)
        assert "operation" not in loaded and "reason" not in loaded["ml"]
        assert loaded["verification"] == problem["verification"]
        assert len(loaded["ml"]["parts"]) == len(problem["ml"]["parts"])
        for part in loaded["ml"]["parts"]:
            for key in RETIRED_PART_KEYS:
                assert get_value(part, key) is None, (name, key)

        # 今の答えと同じに読め, 問いにも確認にも出ない
        assert loaded == upgrade_problem(problem)
        assert check(loaded) == check(problem)
        assert check(old) == check(problem)
        for part in [None] if name != "chained" else [0, 1]:
            assert handoff(old, part) == handoff(problem, part)
        assert describe(old) == describe(problem)

        # 保存し直すとファイルからも消える
        save_problem(loaded, path)
        text = path.read_text(encoding="utf-8")
        for word in ("operation", "backtest", "missing", "link:", "reason"):
            assert word not in text, (name, word)


def test_retired_answers_keep_versions(tmp_path: Path) -> None:
    """
    問いを無くした答えを持つファイルを読み直しても, 書き出し済みの学習の
    プロジェクトとデータセットとモデルの定義が古い扱いにならないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 答えの全体, データセット, モデルの定義の形のバージョン
    for problem in (example_problem("総菜を作る量"),
                    example_problem("クーポンを配る相手 (効果の見積もり)"),
                    policy_problem()):
        old = with_retired(problem)
        assert answer_version(old) == answer_version(problem)
        assert dataset_answer_version(old) == dataset_answer_version(problem)
        assert model_answer_version(old) == model_answer_version(problem)
    chained = umbrella_triage()
    old = with_retired(chained)
    assert answer_version(old) == answer_version(chained)
    assert dataset_answer_version(old) == dataset_answer_version(chained)
    for index in range(2):
        assert model_answer_version(old, index) == model_answer_version(
            chained, index
        )

    # 学習のプロジェクトのコピー (捨てる前の答え) と, 保存し直した元の問題
    copied = tmp_path / "copy.yaml"
    copied.write_text(yaml.safe_dump(with_retired(chained),
                                     allow_unicode=True), encoding="utf-8")
    current = save_problem(load_problem(copied), tmp_path / "current.yaml")
    assert answer_version(load_problem(copied)) == answer_version(current)
    assert answer_version(
        yaml.safe_load(copied.read_text(encoding="utf-8"))
    ) == answer_version(load_problem(tmp_path / "current.yaml"))


def test_drop_keeps_parts_and_reason() -> None:
    """
    捨てる答えが無ければ受け取ったものをそのまま返し, 捨てても段の数は
    変えず, 使わないと答えた問題とまだ答えていない問題の理由は残す
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 捨てる答えが無い問題は同じもの
    problem = upgrade_problem(example_problem("総菜を作る量"))
    assert upgrade_problem(problem) is problem

    # 1 件の説明だけを持つ最後の段も, 空の段として残す. 元は変えない
    chained = umbrella_triage()
    chained["ml"]["parts"].append({"item": "メモだけ"})
    kept = copy.deepcopy(chained)
    upgraded = upgrade_problem(chained)
    assert chained == kept
    assert upgraded["ml"]["parts"][-1] == {}
    assert len(upgraded["ml"]["parts"]) == 3

    # 理由を残す場合
    exit_only = example_problem("問い合わせの振り分け (機械学習なし)")
    assert upgrade_problem(exit_only)["ml"]["reason"] == get_value(
        exit_only, "ml.reason"
    )
    unanswered = answer(exit_only, "ml.use", None)
    put(unanswered, "ml.reason", "まだ決めていない")
    assert upgrade_problem(unanswered)["ml"]["reason"] == "まだ決めていない"
    uses = copy.deepcopy(exit_only)
    uses["ml"]["use"] = True
    assert "reason" not in upgrade_problem(uses)["ml"]


def test_version1_with_only_retired_answers() -> None:
    """
    バージョン 1 で, 移す答えが問いを無くした答えだけでも, 段を作って
    前提の答えを埋め, 問いを無くした答えは捨てることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 件の説明だけと, 指標のつながりだけ
    expected = {"format_version": 3, "ml": {"parts": [{
        "role": "predict", "unit": "row",
        "target": {"source": "column", "kind": "column"},
        "method": "scratch",
    }]}}
    for old in ({"format_version": 1, "ml": {"row": "店ごとの 1 行"}},
                {"format_version": 1,
                 "evaluation": {"link": "誤差が小さいほど損が減る"}}):
        kept = copy.deepcopy(old)
        assert upgrade_problem(old) == expected
        assert old == kept
