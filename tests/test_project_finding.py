from typing import Any

import pytest

from ml_quest import (
    add_part, answer, check, example_problem, new_problem, project_error,
    project_finding, questions
)
from ml_quest.examples import EXAMPLES
from ml_quest.handoff import export_stages

# 作り方の問いと, 書き出せない作り方を選ぶ見本 (効果の見積もりは学習済みの重み
# を読む形を持たない)
METHOD = "ml.parts.0.method"
COUPON = "クーポンを配る相手 (効果の見積もり)"


def answered_until(name: str, last: str, changes: dict[str, Any]) -> dict:
    """
    見本の答えを, 指定した問いまで順に入れる関数

    Parameters
    ----------
    name: str
        見本の名前
    last: str
        最後に答える問いの識別子
    changes: dict[str, Any]
        見本と違う答えにする問いと, その答え

    Returns
    ----------
    problem: dict
        途中まで答えた問題の設定
    """
    # 見本の順のまま, 変える問いだけ答えを替える
    problem = new_problem(name)
    for key, value in EXAMPLES[name]:
        problem = answer(problem, key, changes.get(key, value))
        if key == last:
            break

    return problem


def test_finding_before_other_answers() -> None:
    """
    答えていない問いが残っていても, 答えた問いだけで書き出せないと決まれば,
    変える問いに結んだ error を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 変えるもの (効果の見積もりか値段か) まで答えると型が決まり, 作り方を
    # 変える理由が出る
    problem = answered_until(COUPON, "ml.parts.0.varied", {METHOD: "head"})
    item = project_finding(problem)
    assert item is not None
    assert item["level"] == "error" and item["id"] == METHOD
    assert item["message"].startswith("作り方が「")
    assert item["message"].endswith("。")
    # 書き出せない理由の文も, 答えていない問いの催促より先にこの理由
    assert project_error(problem) == item["message"]


def test_no_finding_until_varied() -> None:
    """
    集め方まで答えても, 変えるもの (効果の見積もりか値段か) が残るうちは
    答えの組み合わせの理由を返さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = answered_until(COUPON, "ml.parts.0.collect", {METHOD: "head"})
    assert project_finding(problem) is None


def test_online_effect_points_to_collect() -> None:
    """
    試して集める効果の見積もりでは, 役割でなく集め方を変える問いとして
    返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 効果を見積もりたい人には, 役割より集め方を変えるほうが近い
    problem = answered_until(
        COUPON, "ml.parts.0.varied", {"ml.parts.0.collect": "online"}
    )
    item = project_finding(problem)
    assert item is not None
    assert item["id"] == "ml.parts.0.collect"
    problem = answer(problem, "ml.parts.0.collect", "log")
    assert project_finding(problem) is None


def test_no_finding_while_type_open() -> None:
    """
    書き出す型を決める問いに答えていないうちは, 答えの組の理由を返さず,
    書き出せない理由は答えていない問いの催促のままにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 作り方に答えた時点では, 集め方 (方策か効果の見積もりか) が残る
    problem = answered_until(COUPON, METHOD, {METHOD: "head"})
    assert project_finding(problem) is None
    message = project_error(problem)
    assert message is not None and "答えてください" in message


def test_no_finding_for_missing_answers() -> None:
    """
    答えていない問いの催促だけで書き出せない間は, 返さないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 見本のままの作り方 (書き出せる組) で, 途中まで答えた
    problem = answered_until(COUPON, "ml.parts.0.collect", {})
    assert project_finding(problem) is None
    assert "答えてください" in (project_error(problem) or "")


def test_no_finding_for_check_error() -> None:
    """
    変える問いか型を決める問いに check の error があれば返さないことを
    確かめる関数 (選択肢に無い値は check が先に伝える)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 知らない役割
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"][0]["role"] = "translate"
    assert any(item["id"] == "ml.parts.0.role" and item["level"] == "error"
               for item in check(problem))
    assert project_finding(problem) is None
    assert "直すところ" in (project_error(problem) or "")


def test_finding_when_settled() -> None:
    """
    答えがそろって渡せる問題では, project_error と同じ理由を, 変える問いに
    結んで返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 書き出せる見本と, 指標をその他にした見本は None (その他の指標は
    # 代わりの指標で書き出す)
    assert project_finding(example_problem("総菜を作る量")) is None
    other = example_problem("解約の引き止め")
    for key, value in (("ml.parts.0.evaluation.metric", "other"),
                       ("ml.parts.0.evaluation.name", "f1"),
                       ("ml.parts.0.evaluation.better", "higher")):
        other = answer(other, key, value)
    assert project_finding(other) is None

    # 効果の見積もりで作り方を学習済みの重みにすると作り方の問いに結ぶ
    problem = answer(example_problem(COUPON), METHOD, "head")
    item = project_finding(problem)
    message = project_error(problem)
    assert item is not None and message is not None
    assert item["id"] == METHOD
    assert item["message"] == message
    # 渡した check の結果を使っても同じ
    assert project_finding(problem, check(problem)) == item


def test_finding_for_chained() -> None:
    """
    段に分けた問題では, 選んだ段の理由を段の問いの場所で返し, 段を選ば
    なければ返さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 段目に 1 段目と同じ答えを入れ, 正解の種類を画像の領域, 作り方を
    # 頭だけにする (学習済みの重みを元に学ぶテンプレートは列の予測だけなので書き出せ
    # ない)
    problem = add_part(example_problem("総菜を作る量"), "傘")
    for key, value in EXAMPLES["総菜を作る量"]:
        if key.startswith("ml.parts.0."):
            moved = "ml.parts.1." + key[len("ml.parts.0."):]
            problem = answer(problem, moved, value)
    problem = answer(problem, "ml.parts.1.target.kind", "mask")
    problem = answer(problem, "ml.parts.1.method", "head")
    assert project_finding(problem) is None
    assert project_finding(problem, part=0) is None
    item = project_finding(problem, part=1)
    message = project_error(problem, part=1)
    assert item is not None and message is not None
    assert item["level"] == "error" and item["id"] == "ml.parts.1.method"
    assert item["message"] == f"「傘」の段: {message.rstrip('。')}。"
    # 段の名前でも同じ. 場所は段に分けた問題の問いにある
    assert project_finding(problem, part="傘") == item
    assert item["id"] in {entry["id"] for entry in questions(problem)}
    # 無い段はエラー. 段が 1 つの問題は 0 番を選んでも同じ
    with pytest.raises(ValueError):
        project_finding(problem, part=2)
    single = example_problem("総菜を作る量")
    single = answer(single, "ml.parts.0.target.kind", "mask")
    single = answer(single, METHOD, "head")
    assert project_finding(single, part=0) == project_finding(single)
    assert project_finding(single) is not None
    with pytest.raises(ValueError):
        project_finding(single, part=1)


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_early_finding_stays(name: str) -> None:
    """
    作り方だけを見本と変えたとき, 答えの途中で返した理由が, 全ての答えを
    入れた後の書き出せない理由と同じになることを確かめる関数 (後の答えで
    書き出せる組にならない. 他の答えも変えると, 後で別の理由に替わることは
    ある)

    見本ごとに, 作り方の全ての選択肢を試す

    Parameters
    ----------
    name: str
        見本の名前

    Returns
    ----------
    None
    """
    # 渡せないうち (答えが途中) に返した理由だけを, 最後の理由と比べる
    if METHOD not in dict(EXAMPLES[name]):
        return
    for method in ("head", "partial", "finetune", "scratch"):
        problem = new_problem(name)
        early = []
        for key, value in EXAMPLES[name]:
            problem = answer(problem, key, method if key == METHOD else value)
            try:
                export_stages(problem)
            except ValueError:
                early.append(project_finding(problem))
        final = project_error(problem)
        for item in early:
            if item is not None:
                assert final is not None
                assert item["message"] == final.rstrip("。") + "。"
