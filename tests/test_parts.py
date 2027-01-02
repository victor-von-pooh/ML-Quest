import ast
import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ml_quest import (
    FORMAT_VERSION, active_value, add_part, answer, answer_version,
    apply_recipe, attach_data,
    chain_of, check, dataset_answer_version, describe, example_problem,
    get_value, handoff,
    make_project, merge_part, new_problem, origin_part, part_outputs,
    part_problem, questions, recipe_from, record_project, remove_part,
    required_features, resolve_choice, skeleton_type, stage_needs,
    upgrade_problem
)
from ml_quest.handoff import drop_columns
from ml_quest.parts import chained_key
from ml_quest.problem import set_value
from ml_quest.questions import PART, PART_CURRENT_TEXTS

# 傘の課題の気象の記録の列
COLUMNS = ["日付", "降水量", "平均気温", "平均湿度", "雲量", "傘"]

# 課題に 1 つの答え
COMMON = {
    "issue.owner": "自分",
    "issue.pain": "傘を持っていくかを毎回迷い, 濡れるか荷物が増える",
    "issue.current": "前の日の天気予報を見て決める",
    "issue.kpi.name": "傘の判断を外した日の割合",
    "issue.kpi.better": "lower",
    "decomposition": [{"cause": "3 日後の天気が分からない",
                       "lever": "3 日後の状態から傘が要るかを決める",
                       "ml": True}],
    "action.what": "折り畳み傘を持っていくか",
    "action.who": "自分",
    "action.when": "3 日前の夜",
    "ml.use": True,
    "verification.success": "外れの割合が今のやり方より小さい",
}

# 1 段目 (3 日後の状態の時系列の予測) の答え
WEATHER = {
    "ml.parts.0.role": "predict", "ml.parts.0.unit": "row",
    "ml.parts.0.output": "value", "ml.parts.0.target.source": "column",
    "ml.parts.0.target.kind": "column", "ml.parts.0.method": "scratch",
    "information.columns": COLUMNS,
    "ml.parts.0.task": "forecasting",
    "ml.parts.0.target.column": "降水量",
    "ml.parts.0.target.extra": ["平均気温", "平均湿度"],
    "ml.parts.0.time_column": "日付",
    "ml.parts.0.available_lag": 1,
    "ml.parts.0.horizon": 3,
    "information.known": ["日付"],
    "information.unknown": ["雲量", "傘"],
    "ml.parts.0.what": "3 日後の降水量, 平均気温, 平均湿度",
    "ml.parts.0.baseline": "前の日と同じ",
    "ml.parts.0.evaluation.metric": "mae",
}

# 2 段目 (傘が要るかの分類) の答え
UMBRELLA = {
    "ml.parts.1.role": "predict", "ml.parts.1.unit": "row",
    "ml.parts.1.output": "class", "ml.parts.1.target.source": "column",
    "ml.parts.1.target.kind": "column", "ml.parts.1.method": "scratch",
    "ml.parts.1.information.columns": COLUMNS,
    "ml.parts.1.task": "classification",
    "ml.parts.1.target.column": "傘",
    "ml.parts.1.positive": "要る",
    "ml.parts.1.information.known": ["降水量", "平均気温", "平均湿度"],
    "ml.parts.1.information.unknown": ["日付", "雲量"],
    "ml.parts.1.from": [{"part": "天気", "output": name, "column": name}
                        for name in ("降水量", "平均気温", "平均湿度")],
    "ml.parts.1.what": "傘が要るか",
    "ml.parts.1.baseline": "予報で雨なら持っていく",
    "ml.parts.1.evaluation.metric": "accuracy",
    "action.part": "傘",
    "action.decision": {"type": "none"},
}


def weather_problem() -> dict:
    """
    傘の課題の 1 段目だけを答えた, 段が 1 つの問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        段が 1 つの問題の設定
    """
    # 課題に 1 つの答えと 1 段目
    problem = new_problem("傘を持っていくか")
    for key, value in {**COMMON, **WEATHER}.items():
        problem = answer(problem, key, value)

    return problem


def umbrella_problem() -> dict:
    """
    傘の課題を 2 つの段に分けて答えた問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        段が 2 つの問題の設定 (確認に error が無い)
    """
    # 段を足し, 1 段目の名前を替えてから 2 段目に答える
    problem = add_part(weather_problem(), "傘")
    problem = answer(problem, "ml.parts.0.id", "天気")
    for key, value in UMBRELLA.items():
        problem = answer(problem, key, value)

    return problem


def errors_of(problem: dict) -> list[str]:
    """
    確認の error の項目の場所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    keys: list[str]
        error の項目の場所の並び
    """
    # error だけ
    keys = [item["id"] for item in check(problem)
            if item["level"] == "error"]

    return keys


def test_version3_reads_version2() -> None:
    """
    バージョン 2 のファイルを段が 1 つのバージョン 3 として読み, 答えの
    バージョンが変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # format_version だけが替わる
    assert FORMAT_VERSION == 3
    old = copy.deepcopy(example_problem("総菜を作る量"))
    old["format_version"] = 2
    new = upgrade_problem(old)
    assert new["format_version"] == 3
    assert {**new, "format_version": 2} == old
    assert answer_version(old) == answer_version(new)

    # 段が 1 つの問いには段の番号を足さない
    assert all("part" not in item for item in questions(new))

    # バージョン 2 のファイルに段は 1 つだけ
    old["ml"]["parts"].append({"id": "2 段目"})
    assert errors_of(old) == ["format_version"]


def test_dataset_answer_version_of_parts() -> None:
    """
    段に分けた問題でも, データセットに効く答えのバージョンが段の中の
    評価の指標と説明の文で替わらず, 段の列の役割で替わることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 段の中の評価の指標, 説明の文, 陽性クラスでは替わらない
    problem = umbrella_problem()
    base = dataset_answer_version(problem)
    for key, value in (("ml.parts.1.evaluation.metric", "f1"),
                       ("ml.parts.1.what", "別の説明"),
                       ("ml.parts.1.positive", "要らない")):
        changed = copy.deepcopy(problem)
        set_value(changed, key, value)
        assert answer_version(changed) != answer_version(problem)
        assert dataset_answer_version(changed) == base

    # 段の列の役割では替わる
    changed = copy.deepcopy(problem)
    set_value(changed, "ml.parts.1.information.known", ["降水量"])
    assert dataset_answer_version(changed) != base


def test_add_and_remove_part() -> None:
    """
    段を足すと上の項目が 1 段目へ移り, 消すと戻ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 足す (名前の無い 1 段目は「1 段目」)
    single = weather_problem()
    chained = add_part(single, "傘")
    assert "information" not in chained
    first, second = chained["ml"]["parts"]
    assert first["id"] == "1 段目"
    assert first["information"] == single["information"]
    assert second == {"id": "傘"}
    with pytest.raises(ValueError, match="既にあります"):
        add_part(chained, "傘")
    with pytest.raises(ValueError, match="名前"):
        add_part(chained, " ")

    # 消すと元に戻る (付けた名前も消え, 答えのバージョンも同じ)
    back = remove_part(chained, "傘")
    assert back == single
    assert answer_version(back) == answer_version(single)
    with pytest.raises(ValueError, match="1 つしか"):
        remove_part(back, 0)


def test_part_problem_and_merge() -> None:
    """
    段の取り出しと戻しで, 段ごとの答えと課題に 1 つの答えが分かれることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 前の段は意思決定しない. 段の中の項目は上へ, つなぎは除く
    problem = umbrella_problem()
    weather = part_problem(problem, "天気")
    assert weather["action"]["decision"] == {"type": "none"}
    assert "part" not in weather["action"]
    assert weather["information"]["known"] == ["日付"]
    umbrella = part_problem(problem, 1)
    assert "from" not in umbrella["ml"]["parts"][0]
    assert umbrella["information"]["known"] == ["降水量", "平均気温",
                                                "平均湿度"]
    with pytest.raises(ValueError, match="ありません"):
        part_problem(problem, "雨")

    # 前の段の課題に 1 つの答えは戻さない. 最後の段からは戻す
    changed = copy.deepcopy(weather)
    changed["issue"]["owner"] = "誰か"
    changed["ml"]["parts"][0]["what"] = "3 日後の状態"
    merged = merge_part(problem, "天気", changed)
    assert merged["issue"]["owner"] == "自分"
    assert merged["ml"]["parts"][0]["what"] == "3 日後の状態"
    assert merged["ml"]["parts"][0]["id"] == "天気"
    changed = copy.deepcopy(umbrella)
    changed["issue"]["owner"] = "誰か"
    merged = merge_part(problem, "傘", changed)
    assert merged["issue"]["owner"] == "誰か"
    assert merged["action"]["part"] == "傘"
    assert merged["ml"]["parts"][1]["from"] == problem["ml"]["parts"][1][
        "from"
    ]
    assert merge_part(problem, "傘", umbrella) == problem


def test_chained_questions() -> None:
    """
    段に分けた問題の問いが, 課題, 段ごと, 課題の残りの順に並ぶことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 段の名前, つなぎ, 最終の答えの段
    items = questions(umbrella_problem())
    ids = [item["id"] for item in items]
    assert ids.index("ml.use") < ids.index("ml.parts.0.id") < ids.index(
        "ml.parts.0.task"
    ) < ids.index("ml.parts.1.id") < ids.index("ml.parts.1.from") < (
        ids.index("ml.parts.1.task")
    ) < ids.index("action.part") < ids.index("action.decision")
    assert "ml.parts.1.information.known" in ids
    assert "information.known" not in ids
    by_id = {item["id"]: item for item in items}
    assert by_id["ml.parts.1.task"]["part"] == 1
    assert by_id["issue.pain"]["part"] is None
    assert by_id["ml.parts.1.from"]["choices"] == [
        {"part": "天気", "output": name}
        for name in ("降水量", "平均気温", "平均湿度")
    ]
    assert by_id["action.part"]["value"] == "傘"
    assert by_id["ml.parts.1.from"]["answered"]
    assert part_outputs(umbrella_problem(), 1) == ["傘"]


def test_asked_questions() -> None:
    """
    飛ばすと後の結果が変わる任意の問いに, 流れで問う印 (ask) が付くことを
    確かめる関数

    正解の列と段のつなぎ, 意思決定, データの分け方を変える任意の問いだけが
    印を持つ. 段に分けた問題でも, 段ごとの問いに印が付く. 陽性クラスは,
    行動を決めない意思決定を答えた後だけ印が外れる (ask_when で外れる場合).
    7 の意思決定にまだ答えていなければ印が付く

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 印は全ての問いが真偽値で持ち, 真は組の問いだけ
    from ml_quest.questions import ASKED, QUESTIONS

    assert all(isinstance(question["ask"], bool) for question in QUESTIONS)
    by_id = {question["id"]: question for question in QUESTIONS}
    assert ASKED == {
        "issue.kind", f"{PART}.target.steps", f"{PART}.target.extra",
        f"{PART}.sets", f"{PART}.sought", f"{PART}.stacked",
        f"{PART}.frames", f"{PART}.goal", f"{PART}.past",
        f"{PART}.horizon_mode",
        f"{PART}.positive",
        f"{PART}.split_time_column", f"{PART}.group_column",
        "information.unknown", "action.current",
        f"{PART}.receives", f"{PART}.materials", f"{PART}.shapes",
        f"{PART}.clues", f"{PART}.movable", f"{PART}.builds",
        f"{PART}.safety", f"{PART}.checks", f"{PART}.truth", f"{PART}.held",
        f"{PART}.collect", "ml.upkeep", f"{PART}.compose.measures",
        f"{PART}.compose.uses", f"{PART}.compose.together",
        f"{PART}.compose.sought", f"{PART}.compose.joined",
        f"{PART}.compose.integers", f"{PART}.compose.goals",
        *(f"{PART}.compose.{name}" for name in (
            "asking", "reply", "refused", "base", "teacher", "paired")),
    }
    assert all(not by_id[key]["required"] for key in ASKED)
    assert {key for key, question in by_id.items()
            if question["ask"]} == ASKED

    # 他の問いを出すかどうかにしか関わらない問いには付けない
    for key in ("issue.guard.name", f"{PART}.consumer",
                f"{PART}.autonomous", f"{PART}.arrival", f"{PART}.traits"):
        assert by_id[key]["ask"] is False, key

    assert by_id[f"{PART}.unit"]["required"] is True

    # 段に分けた問題の問いにも印が付く (段のつなぎに効く, まとめて予測する列)
    items = {item["id"]: item for item in questions(umbrella_problem())}
    assert all(isinstance(item["ask"], bool) for item in items.values())
    assert items["ml.parts.0.target.extra"]["ask"] is True
    assert items["ml.parts.1.split_time_column"]["ask"] is True
    assert items["ml.parts.1.group_column"]["ask"] is True
    assert items["ml.parts.1.id"]["ask"] is False
    assert items["issue.pain"]["ask"] is False

    # 予測の時点では分からない列は, 分かる列と組で問う. 使ってはいけない
    # 列は問わない
    assert items["ml.parts.1.information.unknown"]["ask"] is True
    assert items["ml.parts.1.information.forbidden"]["ask"] is False

    # 段の比べる相手は時系列の予測の段 (3 日後の天気) だけで問う. 最後の
    # 段 (傘. 分類) の今のやり方は問わない
    assert items["ml.parts.0.current"]["title"] == PART_CURRENT_TEXTS["title"]
    assert items["ml.parts.0.current"]["required"] is False
    assert items["ml.parts.0.current"]["ask"] is True
    assert items["action.current"]["ask"] is False

    # 段が 1 つの問題でも, 今のやり方をデータで書く問いは時系列の予測だけで
    # 問う (回帰に変えると, 問いは出たまま流れでは問わない)
    forecast = example_problem("総菜を作る量")
    shown = {item["id"]: item for item in questions(forecast)}
    assert shown["action.current"]["ask"] is True
    regression = answer(forecast, f"{PART}.task", "regression")
    shown = {item["id"]: item for item in questions(regression)}
    assert shown["action.current"]["applies"] is True
    assert shown["action.current"]["ask"] is False

    # 陽性クラスは行動を決めないと答えた分類では問わない (問いは
    # 出たまま. 最後でない段も意思決定しないので問わない)
    assert items["ml.parts.1.positive"]["applies"] is True
    assert items["ml.parts.1.positive"]["ask"] is False
    assert "ask_when" not in items["ml.parts.1.positive"]

    # 振り分けると答えると, 最後の段の陽性クラスだけを問う
    problem = answer(umbrella_problem(), "action.decision", {
        "type": "triage", "miss_cost": 10, "false_alarm_cost": 1,
    })
    items = {item["id"]: item for item in questions(problem)}
    assert items["ml.parts.1.positive"]["ask"] is True

    # 段が 1 つの問題で, 7 にまだ答えていなければ問う (5 は 7 より先に
    # 答えるので, 答えるまで問わないと, 後で振り分けると答えても戻らない)
    single = answer(part_problem(problem, 1), "action.decision", None)
    assert get_value(single, "action.decision") is None
    items = {item["id"]: item for item in questions(single)}
    assert items[f"{PART}.positive"]["ask"] is True

    # 行動を決めないと答えたら問わず, 振り分けると答えたら問う
    single = answer(single, "action.decision", {"type": "none"})
    items = {item["id"]: item for item in questions(single)}
    assert items[f"{PART}.positive"]["applies"] is True
    assert items[f"{PART}.positive"]["ask"] is False
    single = answer(single, "action.decision", {
        "type": "triage", "miss_cost": 10, "false_alarm_cost": 1,
    })
    items = {item["id"]: item for item in questions(single)}
    assert items[f"{PART}.positive"]["ask"] is True

    # 分からない列は画像のデータでは分かる列を問わないので問わない
    assert items["information.unknown"]["ask"] is True
    image = answer(single, "data.source", "/data/x")
    image["data"]["loader"] = "image_folder"
    items = {item["id"]: item for item in questions(image)}
    assert items["information.known"]["applies"] is False
    assert items["information.unknown"]["ask"] is False


def test_chained_answers() -> None:
    """
    段の場所の問いへの答えと, 段の名前の替え方を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 段の名前を替えると, つなぎと最終の答えの段も替わる
    problem = answer(umbrella_problem(), "ml.parts.1.id", "傘の判断")
    assert problem["action"]["part"] == "傘の判断"
    problem = answer(problem, "ml.parts.0.id", "3 日後の天気")
    assert {link["part"] for link in problem["ml"]["parts"][1]["from"]} == {
        "3 日後の天気"
    }
    with pytest.raises(ValueError, match="既にあります"):
        answer(problem, "ml.parts.1.id", "3 日後の天気")
    with pytest.raises(ValueError, match="ありません"):
        answer(problem, "action.part", "雨")

    # 列は段の使える列から. 段ごとの問いを上の場所では答えない
    with pytest.raises(ValueError, match="使えるデータの列"):
        answer(problem, "ml.parts.1.target.column", "気圧")
    with pytest.raises(ValueError, match="段ごとの問い"):
        answer(problem, "information.known", ["降水量"])
    with pytest.raises(ValueError, match="全て書いて"):
        answer(problem, "ml.parts.1.from", [{"part": "3 日後の天気"}])
    with pytest.raises(ValueError, match="前の段が無い"):
        answer(problem, "ml.parts.0.from", [])
    with pytest.raises(ValueError, match="バージョン 1 の名前"):
        answer(problem, "ml.task", "regression")
    problem = answer(problem, "ml.parts.1.task", "regression")
    assert problem["ml"]["parts"][1]["task"] == "regression"
    assert problem["ml"]["parts"][0]["task"] == "forecasting"

    # 要らない問いの古い答えは段ごとに除く
    set_value(problem, "ml.parts.1.time_column", "日付")
    assert get_value(problem, "ml.parts.1.time_column") == "日付"
    assert active_value(problem, "ml.parts.1.time_column") is None
    assert active_value(problem, "ml.parts.0.time_column") == "日付"
    assert active_value(problem, "ml.parts.1.information.known") == [
        "降水量", "平均気温", "平均湿度"
    ]
    assert active_value(problem, "issue.owner") == "自分"


def test_chain_findings() -> None:
    """
    段の形, つなぎ, 最終の答えの段の確認を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 揃った問題は error 無し. 予測を受け取る段の通知
    problem = umbrella_problem()
    found = check(problem)
    assert errors_of(problem) == []
    assert any(item["level"] == "info" and item["id"] == "ml.parts.1.from"
               for item in found)
    assert not any("時点が混ざる" in item["message"] for item in found)

    # つないだ列とつないでいない列を一緒に使うと, 時点が混ざる通知
    mixed = answer(problem, "ml.parts.1.information.unknown", ["日付"])
    mixed = answer(mixed, "ml.parts.1.information.known",
                   ["降水量", "平均気温", "平均湿度", "雲量"])
    infos = [item["message"] for item in check(mixed)
             if item["level"] == "info" and item["id"] == "ml.parts.1.from"
             and "時点が混ざる" in item["message"]]
    assert len(infos) == 1
    assert "3 期先の値" in infos[0] and "雲量 はその日" in infos[0]

    # 1 段目のつなぎ
    broken = copy.deepcopy(problem)
    broken["ml"]["parts"][0]["from"] = problem["ml"]["parts"][1]["from"]
    assert errors_of(broken) == ["ml.parts.0.from"]

    # 段の形 (名前の重なり, 上に置いた項目)
    broken = copy.deepcopy(problem)
    broken["ml"]["parts"][1]["id"] = "天気"
    assert errors_of(broken) == ["ml.parts.1.id"]
    broken = copy.deepcopy(problem)
    broken["information"] = {"columns": COLUMNS}
    assert errors_of(broken) == ["information"]
    single = weather_problem()
    set_value(single, "action.part", "天気")
    assert errors_of(single) == ["action.part"]

    # つなぎ (知らない段, 出力に無い列, 使える列に無い列, 自分の出力, 重なり)
    links = problem["ml"]["parts"][1]["from"]
    cases = [
        ({"part": "雨", "output": "降水量", "column": "降水量"}, "前の段"),
        ({"part": "天気", "output": "雲量", "column": "降水量"}, "出力"),
        ({"part": "天気", "output": "降水量", "column": "風速"},
         "使えるデータの列"),
        ({"part": "天気", "output": "降水量", "column": "傘"}, "予測する列"),
        (links[1], "2 つの出力"),
    ]
    for link, word in cases:
        broken = copy.deepcopy(problem)
        broken["ml"]["parts"][1]["from"] = [link, *links[1:]]
        found = [item for item in check(broken)
                 if item["level"] == "error"]
        assert [item["id"] for item in found] == ["ml.parts.1.from"], word
        assert word in found[0]["message"], word

    # つなぎが無い, 使われない出力, 最終の答えの段
    broken = copy.deepcopy(problem)
    broken["ml"]["parts"][1].pop("from")
    assert errors_of(broken) == ["ml.parts.1.from"]
    broken = copy.deepcopy(problem)
    broken["ml"]["parts"][1]["from"] = links[:1]
    assert any(item["level"] == "warning" and item["id"] == (
        "ml.parts.0.target"
    ) and "平均気温" in item["message"] for item in check(broken))
    broken["action"]["part"] = "天気"
    assert "action.part" in errors_of(broken)
    broken["action"].pop("part")
    assert "action.part" in errors_of(broken)

    # 段ごとの確認は段の場所と段の名前で
    broken = copy.deepcopy(problem)
    broken["ml"]["parts"][0].pop("horizon")
    found = [item for item in check(broken) if item["level"] == "error"]
    assert [item["id"] for item in found] == ["ml.parts.0.horizon"]
    assert found[0]["message"].startswith("「天気」の段: ")


def test_parallel_stages_need_no_link() -> None:
    """
    作る課題と知る課題では, 前の段の出力を使わない段を並べられる. 何かを
    決める課題と, 種類を答えていない課題では, つなぐまで error
    """
    key = "ml.parts.1.from"
    linked = umbrella_problem()
    for kind in ("build", "learn", "decide", None):
        whole = answer(linked, "issue.kind", kind)
        problem = answer(whole, key, None)
        item = {item["id"]: item for item in questions(problem)}[key]
        parallel = kind in ("build", "learn")

        # 問いは今までどおり出し, 任意なら流れで聞く
        assert item["applies"] and not item["answered"]
        assert item["required"] == (not parallel)
        assert item["ask"] == parallel
        assert ("答えなくてかまいません" in item["help"]) == parallel
        assert errors_of(problem) == ([] if parallel else [key])

        # つながない段は何期先までをまとめて当てる段の後ろにも置ける
        ranged = answer(problem, "ml.parts.0.horizon_mode", "range")
        assert ("ml.parts.0.horizon_mode" in errors_of(ranged)) == (
            not parallel
        )

        # つなげば, どの種類でも今までと同じ確認
        joined = answer(whole, "ml.parts.0.horizon_mode", "range")
        assert "ml.parts.0.horizon_mode" in errors_of(joined)
        assert not [item for item in check(whole)
                    if "使わないものとして" in item["message"]]


@pytest.mark.parametrize("kind", ["build", "learn"])
def test_forgotten_link_is_warned(kind: str) -> None:
    """
    前の段が予測する列を予測の時点で分かる列に選んだのに, つないでいない
    段には, 列の名前を入れて warning を出す. 選んでいなければ info だけ
    """
    key = "ml.parts.1.information.known"
    problem = answer(answer(umbrella_problem(), "issue.kind", kind),
                     "ml.parts.1.from", None)
    problem = answer(problem, "ml.parts.1.information.unknown", None)
    predicted = part_outputs(problem, 0)
    forgot = answer(problem, key, ["日付", *predicted])
    found = {item["id"]: item for item in check(forgot)
             if item["id"] in (key, "ml.parts.1.from")}
    assert list(found) == [key] and found[key]["level"] == "warning"
    for name in (*predicted, "「天気」の段", "前の段とつないでいません"):
        assert name in found[key]["message"]

    # 前の段が予測しない列だけなら, 並べた段として扱うことだけを伝える
    apart = answer(answer(problem, key, ["日付"]),
                   "ml.parts.1.information.unknown", [*predicted, "雲量"])
    found = {item["id"]: item for item in check(apart)
             if item["id"] in (key, "ml.parts.1.from")}
    assert list(found) == ["ml.parts.1.from"]
    assert found["ml.parts.1.from"]["level"] == "info"
    assert found["ml.parts.1.from"]["message"].startswith(
        "「傘」の段はほかの段の出力を使わないものとして扱います。"
    )


@pytest.mark.parametrize("kind", ["build", "decide"])
def test_unused_middle_stage_is_told(kind: str) -> None:
    """
    3 段目が 1 段目だけを使い, 2 段目の出力をどの段も使わないときは, つなぎ
    忘れに気付けるように, 作る課題でも 1 つだけ伝える
    """
    # 1 段目と同じ列を予測する段を, 間に入れる
    problem = answer(umbrella_problem(), "issue.kind", kind)
    middle = copy.deepcopy(problem["ml"]["parts"][0])
    problem["ml"]["parts"].insert(1, {**middle, "id": "別の天気"})
    problem = upgrade_problem(problem)
    texts = [item["message"] for item in check(problem)
             if item["id"] == "ml.parts.1.id"]
    told = ["「別の天気」の段の出力はほかのどの段も使いません。成果物として"
            "残すなら、そのままで構いません。"]
    assert texts == (told if kind == "build" else [])

    # どの段もつながない問題では, 並べた段の 1 つずつには伝えない
    apart = answer(problem, "ml.parts.2.from", None)
    assert not [item for item in check(apart)
                if "ほかのどの段も使いません" in item["message"]]


def test_linked_columns_are_known() -> None:
    """
    つないだ列を, 分かる列に選ばなくてもその段の分かる列として扱い,
    戻すときは元の答えに足さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分かる列を答えていない段でも, つないだ列は分かる列で, error は無い
    problem = umbrella_problem()
    problem = answer(problem, "ml.parts.1.information.known", None)
    assert "known" not in problem["ml"]["parts"][1]["information"]
    assert active_value(problem, "ml.parts.1.information.known") == [
        "降水量", "平均気温", "平均湿度"
    ]
    assert errors_of(problem) == []
    assert not any("known" in item["message"] for item in check(problem))
    assert handoff(problem, "傘")["data"]["known"] == [
        "降水量", "平均気温", "平均湿度"
    ]

    # 足した列は戻さない. 元から選んでいた列と, ほかに選んだ列は残す
    umbrella = part_problem(problem, "傘")
    assert merge_part(problem, "傘", umbrella) == problem
    chosen = answer(problem, "ml.parts.1.information.known",
                    ["降水量", "雲量"])
    assert chosen["ml"]["parts"][1]["information"]["known"] == ["雲量"]
    full = umbrella_problem()
    assert full["ml"]["parts"][1]["information"]["known"] == [
        "降水量", "平均気温", "平均湿度"
    ]
    assert merge_part(full, "傘", part_problem(full, "傘")) == full

    # 前の段の分かる列には足さない. 予測する列と使えない列は足さない
    assert part_problem(problem, "天気")["information"]["known"] == ["日付"]
    broken = copy.deepcopy(problem)
    broken["ml"]["parts"][1]["from"] = [
        {"part": "天気", "output": "降水量", "column": "傘"},
        {"part": "天気", "output": "平均気温", "column": "風速"},
        {"part": "天気", "output": "平均湿度", "column": " 平均湿度 "},
    ]
    assert part_problem(broken, "傘")["information"]["known"] == [
        "平均湿度"
    ]

    # 使える列を答えていなければ, つないだ列を全て足す
    empty = copy.deepcopy(problem)
    empty["ml"]["parts"][1]["information"].pop("columns")
    assert part_problem(empty, "傘")["information"]["known"] == [
        "降水量", "平均気温", "平均湿度"
    ]

    # つなぎを消すと, つないでいた列は分かる列から消える (つないだ後に
    # 選んだ列も保存しないので, 選び直す)
    chosen = answer(problem, "ml.parts.1.information.known",
                    ["降水量", "平均気温", "平均湿度"])
    unlinked = answer(chosen, "ml.parts.1.from", [
        {"part": "天気", "output": "降水量", "column": "降水量"}
    ])
    assert active_value(unlinked, "ml.parts.1.information.known") == [
        "降水量"
    ]


def test_linked_column_in_unused() -> None:
    """
    つないだ列が使わない列にもあるとき, つないだ列の文で外すよう伝える
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分からない列と使ってはいけない列の問いごとに 1 件. 一般の「両方に
    # あります」は出さない
    problem = umbrella_problem()
    problem = answer(problem, "ml.parts.1.information.known", None)
    problem = answer(problem, "ml.parts.1.information.unknown",
                     ["日付", "雲量", "降水量", "平均気温"])
    problem = answer(problem, "ml.parts.1.information.forbidden",
                     ["平均湿度"])
    found = [item for item in check(problem) if item["level"] == "error"]
    assert [item["id"] for item in found] == [
        "ml.parts.1.information.unknown",
        "ml.parts.1.information.forbidden",
    ]
    assert found[0]["message"] == (
        "「傘」の段: 降水量、平均気温 は前の段からつないだ列なので、予測する"
        "ときに分かっている列になります。使わない列から外してください。"
    )
    assert "平均湿度 は前の段から" in found[1]["message"]
    assert not any("両方にあります" in item["message"]
                   for item in check(problem))


def test_previous_part_without_columns_is_allowed() -> None:
    """
    前の段に表の列を予測しない段を置いても error にせず, その段を指す列の
    つなぎの代わりに, 受け取るものを聞くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 段目をクラスタリングにすると出力の列が決まらない
    problem = umbrella_problem()
    problem["ml"]["parts"][0]["role"] = "group"
    assert not {"ml.parts.0.role", "ml.parts.1.from",
                "ml.parts.1.uses"} & set(errors_of(problem))
    asked = {item["id"]: item["ask"] for item in questions(problem)
             if item["kind"] in ("links", "uses")}
    assert asked == {"ml.parts.0.uses": False, "ml.parts.1.uses": True}


def test_chained_handoff(tmp_path: Path) -> None:
    """
    段ごとの受け渡し, 段のつなぎ, 段ごとのテンプレートの書き出しと記録を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 段を選ばなければ止まる (黙って 1 段目を読まない)
    problem = umbrella_problem()
    with pytest.raises(ValueError, match="段"):
        handoff(problem)
    for function in (recipe_from, required_features, stage_needs,
                     skeleton_type):
        with pytest.raises(ValueError, match="段に分けて"):
            function(problem)
    with pytest.raises(ValueError, match="段に分けて"):
        resolve_choice(problem, "降水量", "drop")

    # 他の段の形が崩れていれば, 段の受け渡しも止まる
    broken = copy.deepcopy(problem)
    broken["ml"]["parts"][1]["from"] = "bad"
    with pytest.raises(ValueError, match="つなぎ"):
        handoff(broken, 0)

    # 段ごとの受け渡しと段のつなぎ
    weather = handoff(problem, "天気")
    assert weather["chain"]["outputs"] == ["降水量", "平均気温", "平均湿度"]
    assert weather["chain"]["final"] is False
    assert weather["data"]["target"] == "降水量"
    umbrella = handoff(problem, 1)
    assert umbrella["chain"]["inputs"][0] == {
        "part": "天気", "output": "降水量", "column": "降水量"
    }
    assert stage_needs(problem, "傘")["train"]["needed"]
    assert skeleton_type(problem, "傘") == "column"
    chain = chain_of(problem)
    assert [item["id"] for item in chain["parts"]] == ["天気", "傘"]
    assert chain["final"] == "傘"
    assert chain["decision"] is None
    assert chain_of(weather_problem()) is None
    sentences = describe(problem)
    assert "段: 天気 → 傘。" in sentences
    assert "「傘」の段の入力 降水量: 「天気」の段の出力 降水量。" in sentences

    # 段ごとのテンプレート (コピーは段が 1 つで, 元の段の名前を持つ) と記録
    origin = tmp_path / "problem.yaml"
    for name in ("天気", "傘"):
        path = tmp_path / name
        make_project(problem, path, part=name, origin=origin)
        copied = yaml.safe_load((path / "problem.yaml").read_text(
            encoding="utf-8"
        ))
        assert origin_part(copied) == name
        assert len(copied["ml"]["parts"]) == 1
        assert answer_version(copied) == answer_version(
            part_problem(problem, name)
        )
        problem = record_project(problem, path, part=name)
    assert "project" not in problem
    assert [item["project"]["path"] for item in problem["ml"]["parts"]] == [
        str((tmp_path / name).resolve()) for name in ("天気", "傘")
    ]
    assert [item["project"] for item in chain_of(problem)["parts"]] == [
        str((tmp_path / name).resolve()) for name in ("天気", "傘")
    ]
    with pytest.raises(ValueError, match="段に分けて"):
        make_project(problem, tmp_path / "all")


def test_part_current(tmp_path: Path) -> None:
    """
    最後でない段の比べる相手を問い, 段の中に書き, 取り出した段では
    action.current としてテンプレートが比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 最後でない段だけに問いがあり, 種類は action.current と同じ
    problem = umbrella_problem()
    items = {item["id"]: item for item in questions(problem)}
    asked = items["ml.parts.0.current"]
    assert asked["kind"] == "baseline" and asked["part"] == 0
    assert asked["applies"] and not asked["answered"]
    assert asked["title"] == PART_CURRENT_TEXTS["title"]
    assert asked["choices"] == items["action.current"]["choices"]
    assert "ml.parts.1.current" not in items

    # 答えは段の中に入り, 課題の今のやり方とは別
    today = {"type": "lag", "periods": 3}
    problem = answer(problem, "ml.parts.0.current", today)
    assert problem["ml"]["parts"][0]["current"] == today
    assert get_value(problem, "action.current") is None
    assert active_value(problem, "ml.parts.0.current") == today
    final = {"type": "column", "column": "雲量"}
    problem = answer(problem, "action.current", final)
    assert problem["ml"]["parts"][0]["current"] == today
    with pytest.raises(ValueError, match="最後の段"):
        answer(problem, "ml.parts.1.current", today)

    # 取り出すと段の答えが action.current. 他の問いに答えても残る
    assert part_problem(problem, "天気")["action"]["current"] == today
    assert "current" not in part_problem(problem, "天気")["ml"]["parts"][0]
    assert part_problem(problem, "傘")["action"]["current"] == final
    problem = answer(problem, "ml.parts.0.baseline", "今日と同じ")
    assert problem["ml"]["parts"][0]["current"] == today
    merged = merge_part(problem, 0, part_problem(problem, 0))
    assert merged == problem

    # 段の比べる相手の確認は段の場所に, 最後の段の current は使わない
    assert chained_key(problem, 0, "action.current") == "ml.parts.0.current"
    assert chained_key(problem, 1, "action.current") == "action.current"
    assert chained_key(problem, 0, "information.known") == (
        "ml.parts.0.information.known"
    )
    misused = answer(problem, "ml.parts.0.current",
                     {"type": "column", "column": "日付"})
    found = [item for item in check(misused)
             if item["id"] == "ml.parts.0.current"]
    assert found and found[0]["message"].startswith("「天気」の段: ")
    assert not any(item["id"] == "ml.parts.1.current"
                   for item in check(problem))
    stray = copy.deepcopy(problem)
    stray["ml"]["parts"][1]["current"] = today
    assert any(item["id"] == "ml.parts.1.current"
               and item["level"] == "warning" for item in check(stray))

    # 段を消して最後になった段の比べる相手は, 課題の今のやり方が空なら
    # そこへ移す
    single = remove_part(answer(problem, "action.current", None), "傘")
    assert single["action"]["current"] == today
    assert "current" not in single["ml"]["parts"][0]
    kept = remove_part(problem, "傘")
    assert kept["action"]["current"] == final
    assert "current" not in kept["ml"]["parts"][0]

    # 段のテンプレートのコピーは action.current を持ち, データがあれば比べる (データ
    # を読む ML-EDA が無ければ飛ばす)
    pytest.importorskip("ml_eda")
    source = tmp_path / "weather.csv"
    frame = {name: [float(day % 5) for day in range(40)]
             for name in COLUMNS[1:]}
    frame["日付"] = pd.date_range("2025-01-01", periods=40).strftime(
        "%Y-%m-%d"
    )
    frame["傘"] = ["要る" if day % 2 else "要らない" for day in range(40)]
    pd.DataFrame(frame)[COLUMNS].to_csv(source, index=False)
    weather = attach_data(part_problem(problem, 0), str(source))
    problem = merge_part(problem, 0, weather)
    path = tmp_path / "天気"
    make_project(problem, path, part="天気", accept_errors=True)
    copied = yaml.safe_load((path / "problem.yaml").read_text(
        encoding="utf-8"
    ))
    assert copied["action"]["current"] == today
    script = (path / "train.py").read_text(encoding="utf-8")
    assert "CURRENT = {'type': 'lag', 'periods': 3}" in script


def test_part_current_reason(tmp_path: Path) -> None:
    """
    最後でない段で比べる相手に答えていないとき, 比べない理由の文が段の
    比べる相手の場所を指すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 段目の比べる相手に答えずに書き出すと, 理由は ml.parts.0.current を
    # 指し, action.current を指さない (データを読む ML-EDA が無ければ飛ばす)
    pytest.importorskip("ml_eda")
    source = tmp_path / "weather.csv"
    frame = {name: [float(day % 5) for day in range(40)]
             for name in COLUMNS[1:]}
    frame["日付"] = pd.date_range("2025-01-01", periods=40).strftime(
        "%Y-%m-%d"
    )
    frame["傘"] = ["要る" if day % 2 else "要らない" for day in range(40)]
    pd.DataFrame(frame)[COLUMNS].to_csv(source, index=False)
    problem = umbrella_problem()
    problem = merge_part(
        problem, 0, attach_data(part_problem(problem, 0), str(source))
    )
    path = tmp_path / "天気"
    make_project(problem, path, part="天気", accept_errors=True)
    for name in ["train.py", "README.md"]:
        text = (path / name).read_text(encoding="utf-8")
        flat = text.replace("\n", "").replace("#", "").replace(" ", "")
        assert "ml.parts.0.current" in flat, name
        assert "action.current" not in flat, name

    # 判定の文に足す問いも, 段の比べる相手の問い
    script = (path / "train.py").read_text(encoding="utf-8")
    assert "\nUNTESTED = {" in script
    title = PART_CURRENT_TEXTS["title"]
    assert f'"question": "{title}"' in script

    # 比べなかった理由は画面の文の句読点で書き, コメントは「, 」のまま
    found = next(
        node.value for node in ast.parse(script).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "UNTESTED"
    )
    reason = ast.literal_eval(found)["untested"]["reason"]
    assert reason == (
        "問題にこの段の比べる相手をデータで書いていない (この段の予測を"
        "データの上の何と比べるかの問い、ml.parts.0.current)。"
    )
    flat = script.replace("\n#", "").replace(" ", "")
    assert "の問い,ml.parts.0.current)ので,今のやり方とは比べない" in flat


def test_part_current_known() -> None:
    """
    段の比べる相手の k 期前が, 決める時点でまだ分からない値を使うときに
    確認が通知することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 3 期先を当て 1 期前まで分かるので, k が 3 なら相手だけが決める時点で
    # 分からない値を使い, 4 なら分かる値だけになる
    problem = umbrella_problem()
    early = answer(problem, "ml.parts.0.current",
                   {"type": "lag", "periods": 3})
    found = [item for item in check(early)
             if item["id"] == "ml.parts.0.current"]
    assert [item["level"] for item in found] == ["warning"]
    assert "k を 4 以上" in found[0]["message"]
    fair = answer(problem, "ml.parts.0.current",
                  {"type": "lag", "periods": 4})
    assert not any(item["id"] == "ml.parts.0.current"
                   for item in check(fair))


def test_part_drops_undecided_columns() -> None:
    """
    段の分かる列に入れていない列を, 下書きで落として反映で問うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 段目の分からない列を消し, 分かる列だけを答えた形 (雲量と日付は
    # 決めていない列)
    problem = umbrella_problem()
    problem = answer(problem, "ml.parts.1.information.unknown", None)
    umbrella = handoff(problem, "傘")
    assert umbrella["data"]["drop"] == ["日付", "雲量"]
    projected = part_problem(problem, "傘")
    recipe = recipe_from(projected)["recipe"]
    assert recipe["steps"][0] == {"op": "drop_columns",
                                  "columns": ["日付", "雲量"]}

    # 決めていない列を使うレシピは, 段の列の使い方で問う
    used = dict(recipe, steps=recipe["steps"][1:])
    result = apply_recipe(projected, used)
    assert [item["column"] for item in result["choices"]] == ["日付", "雲量"]
    assert apply_recipe(projected, recipe)["choices"] == []
    moved = resolve_choice(result["problem"], "雲量", "known")
    assert "雲量" in get_value(moved, "information.known")
    assert handoff(merge_part(problem, "傘", moved), "傘")["data"][
        "drop"
    ] == ["日付"]

    # 分かる列を答えていなければ, 決めていない列は落とさない
    unanswered = answer(projected, "information.known", None)
    assert drop_columns(unanswered) == []
