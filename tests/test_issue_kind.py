import re
from pathlib import Path

import pytest
from ml_quest import (
    EXAMPLES, answer, check, describe, example_problem, handoff, make_project,
    new_problem, question_table, questions, upgrade_problem
)
from ml_quest.check import unknown_choices
from ml_quest.questions import BY_ID, PART

# 使って何かを決める課題だけで聞く問い (守る線の細かい問いは, 名前を
# 答えた後に出るので含めない)
DECIDE_ONLY = {
    "issue.owner", "issue.current", "issue.kpi.name", "issue.kpi.unit",
    "issue.kpi.better", "issue.kpi.current", "issue.kpi.target",
    "issue.guard.name", "decomposition", "action.what", "action.who",
    "action.when",
}

# 種類ごとの, 前半に残る 1 問の題と要約の見出し
PAINS = {"build": ("何を作りたいですか", "作りたいもの"),
         "learn": ("何を知りたいですか", "知りたいこと")}

# 作る課題と知る課題で聞かない問いを, 節の番号で指す文
DANGLING = re.compile(r"(?<![\d.])[1-4] (?:の「|の節|で決める)|分解した手")


def shown(problem: dict) -> dict[str, dict]:
    """
    今の答えのもとで聞く問いを, 識別子から引ける形で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    items: dict[str, dict]
        問いの識別子から問い
    """
    items = {item["id"]: item for item in questions(problem)
             if item["applies"]}

    return items


def test_front_questions_by_kind() -> None:
    """
    前半 (1〜4 の節) で聞く問いが, 課題の種類で変わることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 種類を答えていない問題は, 使って何かを決める課題と同じ問い
    problem = new_problem("試し")
    front = {key for key, item in shown(problem).items()
             if item["section"] <= 4}
    assert front == DECIDE_ONLY | {"issue.kind", "issue.pain"}
    decided = answer(problem, "issue.kind", "decide")
    assert set(shown(decided)) == set(shown(problem))
    assert shown(decided)["issue.pain"]["title"] == "何に困っていますか"

    # 作る課題と知る課題は 1 問だけ. 題と説明も替わる
    for kind, (title, _) in PAINS.items():
        items = shown(answer(problem, "issue.kind", kind))
        assert {key for key, item in items.items()
                if item["section"] <= 4} == {"issue.kind", "issue.pain"}
        assert items["issue.pain"]["title"] == title
        assert items["issue.pain"]["help"] != BY_ID["issue.pain"]["help"]
        assert "kind_texts" not in items["issue.pain"]

    # 選択肢に無い種類は断る
    with pytest.raises(ValueError, match="何をする課題ですか"):
        answer(problem, "issue.kind", "other")


def test_kind_is_asked_once_for_new_problem() -> None:
    """
    課題の種類は新しい問題の流れで聞き, 何を決めるかに答えた問題では
    聞かないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 新しい問題では先頭で聞く
    problem = new_problem("試し")
    first = questions(problem)[0]
    assert first["id"] == "issue.kind"
    assert first["ask"] is True and first["required"] is False

    # 種類の問いより前に作った問題 (種類の答えだけが無い問題). 流れで
    # 聞かず, 確認の文も増えず, 読んでも種類の答えを足さない
    # (答えのバージョンが替わると, 作った結果が古いと出るため)
    for name in EXAMPLES:
        current = example_problem(name)
        old = answer(current, "issue.kind", None)
        assert questions(old)[0]["ask"] is False, name
        assert check(old) == check(current), name
        assert describe(old) == describe(current), name
        assert "kind" not in upgrade_problem(old)["issue"], name


@pytest.mark.parametrize("kind", list(PAINS))
def test_texts_do_not_point_to_hidden_questions(kind: str) -> None:
    """
    作る課題と知る課題で聞く問いの題と説明が, 聞かない節を指さないことを
    確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 例ごとに出る後半の問い (時系列, 分類, 画像, 音声, 効果) の文
    for name in EXAMPLES:
        problem = answer(example_problem(name), "issue.kind", kind)
        for key, item in shown(problem).items():
            for text in (item["title"], item["help"]):
                assert not DANGLING.search(text), (name, key, text)


@pytest.mark.parametrize("kind", list(PAINS))
def test_missing_message_uses_kind_title(kind: str) -> None:
    """
    答えの催促とエラーの文が, 画面の問いと同じ題で出ることを確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 画面と同じ題
    problem = answer(new_problem("試し"), "issue.kind", kind)
    messages = [item["message"] for item in check(problem)
                if item["id"] == "issue.pain"]
    assert messages == [f"「{PAINS[kind][0]}」に答えてください。"]
    with pytest.raises(ValueError, match=PAINS[kind][0]):
        answer(problem, "issue.pain", True)


@pytest.mark.parametrize("kind", list(PAINS))
def test_old_answers_are_not_used(kind: str) -> None:
    """
    種類を変えた後に残る古い答えを, 要約, 確認, 受け渡しに使わないことを
    確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 守る線まで答えた例の種類を変える. 前半の答えは要約に出さない
    base = example_problem("解約の引き止め")
    problem = answer(base, "issue.kind", kind)
    text = describe(problem)[0]
    assert text == f"{PAINS[kind][1]}: 毎月の解約が多く、会員が減っている。"
    for head in ("今のやり方: ", "解けたと言える指標: ",
                 "ガードレール指標: ", "決めること: "):
        assert any(line.startswith(head) for line in describe(base)), head
        assert not any(line.startswith(head)
                       for line in describe(problem)), head

    # 向きと逆の目指す値と, 機械学習で手伝う手の無い分解も, 聞かない問い
    # なので直すように言わない
    wrong = answer(base, "issue.kpi.target", 900)
    wrong = answer(wrong, "decomposition", [
        {"cause": "案内が分かりにくい", "lever": "案内を書き直す", "ml": False}
    ])
    asked = {"issue.kpi.target", "decomposition"}
    assert asked <= {item["id"] for item in check(wrong)}
    hidden = answer(wrong, "issue.kind", kind)
    assert not asked & {item["id"] for item in check(hidden)}
    assert handoff(hidden)["inference"]["guard"] is None

    # 種類を戻せば, 答えは元のまま使える
    assert describe(answer(problem, "issue.kind", "decide")) == describe(base)


@pytest.mark.parametrize("kind", list(PAINS))
def test_decision_does_not_match_kind(kind: str) -> None:
    """
    作る課題と知る課題に行動の損得があれば見直しを出し, 意思決定しないなら
    出さないことを確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 損得が残っていれば見直し (書き出しは止めない)
    base = example_problem("総菜を作る量")
    problem = answer(base, "issue.kind", kind)
    found = [item for item in check(problem) if item["id"] == "issue.kind"]
    assert [item["level"] for item in found] == ["warning"]
    assert "使って何かを決める" in found[0]["message"]
    assert not [item for item in check(problem) if item["level"] == "error"]

    # 意思決定しないか, 使って何かを決める課題なら出さない
    for fine in (answer(problem, "action.decision", {"type": "none"}), base):
        assert not [item for item in check(fine)
                    if item["id"] == "issue.kind"]


def test_make_project_without_front_answers(tmp_path: Path) -> None:
    """
    作る課題は, 前半の 1 問だけで学習のプロジェクトを書き出せることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時フォルダ

    Returns
    ----------
    None
    """
    # 使って何かを決める課題だけの答えを入れない, 画像の仕分け
    name = next(name for name in EXAMPLES if "図形の写真" in name)
    problem = example_problem(name)
    for key in DECIDE_ONLY:
        problem = answer(problem, key, None)
    assert [item for item in check(problem) if item["level"] == "error"]
    problem = answer(problem, "issue.kind", "build")
    problem = answer(problem, "issue.pain", "図形の写真を見分けるモデル")
    assert not [item for item in check(problem) if item["level"] == "error"]

    # README の要約にも作りたいものが出る
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text("utf-8")
    assert "- 作りたいもの: 図形の写真を見分けるモデル。" in readme
    assert "誰かの課題" not in readme and "決めること: " not in readme


def test_unknown_kind_in_file() -> None:
    """
    ファイルに手で書いた知らない種類を見直しにし, 使って何かを決める課題と
    して聞くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 知らない値は見直し, 文字列でない値は形のエラー
    problem = example_problem("総菜を作る量")
    problem["issue"]["kind"] = "make"
    assert DECIDE_ONLY <= set(shown(problem))
    assert not [item for item in check(problem) if item["level"] == "error"]
    assert "issue.kind" in {item["id"] for item in unknown_choices(problem)}
    problem["issue"]["kind"] = ["build"]
    assert "issue.kind" in {item["id"] for item in check(problem)
                            if item["level"] == "error"}


def test_table_shows_every_title() -> None:
    """
    手引きの表に, 課題の種類で替わる題が全て出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 替わる題をつなぎ, 替わらない題はそのまま
    rows = {row["key"]: row for row in question_table()}
    assert rows["issue.pain"]["title"] == (
        "何に困っていますか / 何を作りたいですか / 何を知りたいですか"
    )
    assert rows["verification.success"]["title"] == "どうなれば成功ですか"
    lag = rows["ml.parts.N.available_lag"]["title"]
    assert lag.count(" / ") == 1
    assert BY_ID[f"{PART}.available_lag"]["title"] in lag
    assert [item["value"] for item in rows["issue.kind"]["choices"]] == [
        "decide", "build", "learn"
    ]
