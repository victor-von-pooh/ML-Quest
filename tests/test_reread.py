"""
データを入れた後に読み方に効く答えが変わったときの, 読み直しと重ね方を確認する
テスト
"""
import copy
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    answer, answer_version, attach_data, check, data_changes, form_support,
    example_problem, get_value, make_project, new_problem, overlay_data,
    project_error, questions, recipe_from, reread_data, stale_message,
    stale_reading
)
from ml_quest.questions import AHEAD, AHEAD_TITLE, MAX_ACTIONS
from ml_quest.support import ahead_hint

from test_demonstrations import (
    ACTION, action_names, finished, robot_problem, write_records
)

PART = "ml.parts.0"
COLUMNS = "information.columns"

# 日の列 (推定される時刻の列) と, 月の列のある表の, 日の間隔と月の間隔 (秒)
DAY, MONTH = 86400.0, 31 * 86400.0


def write_table(path: Path) -> Path:
    """
    日の列 day と月の列 month のある表を書く関数

    Parameters
    ----------
    path: Path
        書くファイル

    Returns
    ----------
    path: Path
        書いたファイル
    """
    count = 36
    pd.DataFrame({
        "day": pd.date_range("2024-01-01", periods=count),
        "month": pd.date_range("2021-01-01", periods=count, freq="MS"),
        "memo": np.arange(count) % 5, "sales": np.arange(count) * 1.5,
    }).to_csv(path, index=False)

    return path


def write_waves(path: Path) -> Path:
    """
    1 件が 1 次元の波形と, 1 件に 1 つの値を .npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル

    Returns
    ----------
    path: Path
        書いたファイル
    """
    waves = np.random.default_rng(0).normal(size=(12, 16)).astype("float32")
    np.savez(path, x=waves, force=waves.mean(axis=1))

    return path


def answered(problem: dict, answers: dict[str, Any]) -> dict:
    """
    問いに順に答える関数

    Parameters
    ----------
    problem: dict
        問題の設定
    answers: dict[str, Any]
        段の中の問いの名前から答え

    Returns
    ----------
    problem: dict
        答えた問題の設定
    """
    for key, value in answers.items():
        problem = answer(problem, f"{PART}.{key}", value)

    return problem


def settings(problem: dict) -> dict:
    """
    比べるために, 作った時刻と変えた時刻を除いた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    settings: dict
        時刻を除いた問題の設定
    """
    settings = {key: value for key, value in problem.items()
                if key not in ("created_at", "updated_at")}

    return settings


@pytest.fixture
def start() -> dict:
    """
    モデルを使うと答えた問題の設定を返すフィクスチャ

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    problem = answer(new_problem("試し"), "ml.use", True)

    return problem


# 月ごとの値の先を当てる課題の答え
FORECAST = {"role": "predict", "target.kind": "column",
            "task": "forecasting", "time_column": "month"}


@pytest.mark.parametrize("name, answers, key", [
    ("sales.csv", FORECAST, "time_column"),
    ("waves.npz", {"materials": ["signal"]}, "materials"),
    ("waves.npz", {"role": "predict", "target.kind": "array"}, "target.kind"),
])
def test_data_can_come_first(
    start: dict, tmp_path: Path, name: str, answers: dict, key: str
) -> None:
    """
    時刻の列か, 数値の配列を使うことに答える前にデータを入れても, 読み直すと,
    答えてから入れたのと同じ問題の設定になる

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ
    name: str
        データのファイル
    answers: dict
        答え
    key: str
        変わったと伝える問い

    Returns
    ----------
    None
    """
    write = write_table if name.endswith(".csv") else write_waves
    source = write(tmp_path / name)
    later = attach_data(answered(start, answers), source)
    early = answered(attach_data(start, source), answers)
    assert settings(early) != settings(later)
    assert stale_reading(early) == [f"{PART}.{key}"]
    again = reread_data(early)
    assert settings(again) == settings(later)
    assert stale_reading(again) == []


@pytest.mark.parametrize("cameras, materials", [
    (("top",), ["image", "series"]), ((), ["trajectory"]),
])
@pytest.mark.parametrize("first", ["data", None])
def test_records_are_overlaid(
    tmp_path: Path, cameras: tuple, materials: list[str], first: str
) -> None:
    """
    実演の記録を別に読んで今の答えに重ねても, 記録から決まる答えが入り, 直に
    入れたのと同じ問題の設定になる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cameras: tuple
        カメラの名前
    materials: list[str]
        入力データ
    first: str
        data なら, 形に答える前に記録を入れる

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records", cameras)
    whole = robot_problem(materials, records, first=first)
    empty = robot_problem(materials)
    attached = attach_data(empty, records, options={"chunk": 2})
    joined = overlay_data(empty, attached)
    assert get_value(joined, f"{PART}.target.column") == action_names(2)[0]
    assert get_value(joined, f"{PART}.target.extra") == action_names(2)[1:]
    assert settings(joined) == settings(attached)
    names = ("target", "group_column", "split", "task")
    assert {name: get_value(joined, f"{PART}.{name}") for name in names} == {
        name: get_value(whole, f"{PART}.{name}") for name in names
    }
    assert get_value(joined, "information") == get_value(
        whole, "information"
    )


def test_reading_is_not_repeated(start: dict, tmp_path: Path) -> None:
    """
    読み方が変わらない答え (推定と同じ時刻の列, 表のファイルでの入力データ) と,
    配列として読めないファイルでは, 読み直しを求め続けない

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = attach_data(start, write_table(tmp_path / "sales.csv"))
    assert stale_reading(start) == stale_reading(table) == []
    for answers in ({**FORECAST, "time_column": "day"},
                    {"materials": ["signal"]}):
        assert stale_reading(answered(table, answers)) == []

    # 入力と正解の配列の組でない .npy は, 読み直しても表のまま
    np.save(tmp_path / "rows.npy", np.arange(12.0).reshape(4, 3))
    rows = attach_data(start, tmp_path / "rows.npy")
    rows = answered(rows, {"materials": ["signal"]})
    if stale_reading(rows):
        again = reread_data(rows)
        assert stale_reading(again) == []


def test_old_settings_are_read_once(start: dict, tmp_path: Path) -> None:
    """
    何の答えで読んだかの記録が無い前の問題の設定は, 時刻の列に答えていれば
    1 度だけ読み直す. 記録の有無で, 答えのバージョンは変わらない

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_table(tmp_path / "sales.csv")
    saved = attach_data(answered(start, FORECAST), source)
    old = copy.deepcopy(saved)
    del old["data"]["reading"]
    assert answer_version(old) == answer_version(saved)
    assert stale_reading(old) == [f"{PART}.time_column"]
    again = reread_data(old)
    assert stale_reading(again) == []
    assert data_changes(old, again) == []

    # 時刻の列に答えていなければ読まない
    plain = attach_data(start, source)
    del plain["data"]["reading"]
    assert stale_reading(plain) == []


def test_work_waits_for_rereading(start: dict, tmp_path: Path) -> None:
    """
    時刻の列を変えて読み直す前は, 前の間隔のまま前処理の手順と学習のプロジェ
    クトを作らずに, 何を読み直すかを伝える. 「それでも書き出す」でも作らない.
    読み直すと, 答えてから入れたのと同じものができる

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_table(tmp_path / "sales.csv")
    monthly = example_problem("総菜を作る量")
    for key, value in {
        COLUMNS: ["day", "month", "memo", "sales"],
        f"{PART}.series_by": None, f"{PART}.time_column": "month",
        "information.known": ["memo"], "information.unknown": None,
    }.items():
        monthly = answer(monthly, key, value)
    later = attach_data(monthly, source)
    early = answer(attach_data(
        answer(monthly, f"{PART}.time_column", "day"), source
    ), f"{PART}.time_column", "month")
    assert get_value(early, "data.interval_seconds") == DAY
    message = stale_message(early)
    assert message.startswith(
        "入れたデータの読み方が、「時刻の列はどれですか」の今の答えと合っていま"
        "せん。"
    )
    project = tmp_path / "project"
    for work in (
        lambda: recipe_from(early), lambda: make_project(early, project),
        lambda: make_project(early, project, accept_errors=True),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            work()
    assert not project.exists() and project_error(early) is None

    # どの時刻の列で読んだかの記録が無い前の問題の設定は, 止めない. 時刻の列に
    # 答えない課題に替えたら, 間隔を使わない
    old = copy.deepcopy(later)
    del old["data"]["reading"]
    assert stale_reading(old) != [] and recipe_from(old) == recipe_from(later)
    other = answer(later, f"{PART}.task", "regression")
    assert stale_reading(other) != [] and stale_message(other) is None

    # 読み直した後と, 時刻の列を元に戻したとき
    again = reread_data(early)
    assert stale_message(again) is None
    assert recipe_from(again) == recipe_from(later)
    assert f"{int(MONTH)}s" in str(recipe_from(again)["recipe"])
    assert "train.py" in make_project(again, project)
    back = answer(early, f"{PART}.time_column", "day")
    assert stale_message(back) is None
    assert f"{int(DAY)}s" in str(recipe_from(back)["recipe"])


def test_own_answers_are_kept(start: dict, tmp_path: Path) -> None:
    """
    読み直しても, 使う人が外した列, レシピ, コピーの元の場所は残り, 時刻の
    間隔だけが変わったと伝える

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_table(tmp_path / "sales.csv")
    problem = attach_data(start, source, copy_to=tmp_path / "copies")
    problem = answer(problem, COLUMNS, ["day", "month", "sales"])
    problem["data"]["recipe"] = {"steps": []}
    early = answered(problem, FORECAST)
    again = reread_data(early)
    assert get_value(again, COLUMNS) == ["day", "month", "sales"]
    assert get_value(again, "data.recipe") == {"steps": []}
    assert get_value(again, "data.origin") == str(source.resolve())
    assert get_value(again, "data.source") == get_value(early, "data.source")
    assert data_changes(early, again) == [{
        "id": "data.interval_seconds", "title": "時刻の間隔",
        "before": DAY, "after": MONTH, "text": "時刻の間隔: 1 日 → 31 日",
    }]

    # コピーが消えていれば, 元の場所から読む
    Path(get_value(early, "data.source")).unlink()
    assert settings(reread_data(early))["data"]["interval_seconds"] == MONTH


def test_answers_during_reading_are_kept(
    start: dict, tmp_path: Path
) -> None:
    """
    読んでいる間に進んだ答えは, 重ねた後も残る. 読み方に効く答えが進んで
    いれば, もう 1 度読み直すと伝える

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    early = attach_data(start, write_table(tmp_path / "sales.csv"))
    early = answered(early, FORECAST)
    again = reread_data(early)
    now = answered(early, {"target.column": "sales"})
    now = answer(now, COLUMNS, ["day", "month", "sales"])
    now["data"]["export"] = {"name": "選んだ名前"}
    joined = overlay_data(now, again, keep=True)
    assert get_value(joined, f"{PART}.target.column") == "sales"
    assert get_value(joined, COLUMNS) == ["day", "month", "sales"]
    assert get_value(joined, "data.export") == {"name": "選んだ名前"}
    assert get_value(joined, "data.interval_seconds") == MONTH
    assert stale_reading(joined) == []

    # 新しく入れたデータなら, 読んだ列の全てに替える
    assert "memo" in get_value(overlay_data(now, again), COLUMNS)
    moved = answered(now, {"time_column": "day"})
    joined = overlay_data(moved, again, keep=True)
    assert stale_reading(joined) == [f"{PART}.time_column"]


def test_other_data_is_not_replaced(start: dict, tmp_path: Path) -> None:
    """
    読み直している間に別のデータを入れたか, データを外していれば, 前のデータを
    読み直した結果は重ねない

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    early = attach_data(start, write_table(tmp_path / "sales.csv"))
    early = answered(early, FORECAST)
    again = reread_data(early)
    other = attach_data(early, write_table(tmp_path / "other.csv"))
    removed = copy.deepcopy(early)
    removed.pop("data")
    for now in (other, removed):
        joined = overlay_data(now, again, keep=True)
        assert joined == now and joined is not now
        assert data_changes(now, joined) == []


def test_chosen_actions_are_kept(tmp_path: Path) -> None:
    """
    実演の記録を別の歩数で読み直して重ねても, 正解から外した行動と, 使える
    データの列から外した列は外したまま, 残した行動だけを新しい歩数に広げる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records", ("top",))
    problem = robot_problem(["image", "series"], records)
    kept = [name for name in action_names(2) if not name.endswith("tilt")]
    problem = answered(problem, {"target.extra": kept[1:]})
    columns = [name for name in get_value(problem, COLUMNS)
               if name != "timestamp"]
    problem = answer(problem, COLUMNS, columns)
    problem = answered(problem, {"target.steps": 3})
    again = reread_data(problem)
    kept = [name for name in action_names(3) if not name.endswith("tilt")]
    assert [get_value(again, f"{PART}.target.column"),
            *get_value(again, f"{PART}.target.extra")] == kept
    assert "timestamp" not in get_value(again, COLUMNS)
    assert set(action_names(3)) <= set(get_value(again, COLUMNS))
    assert not [item for item in check(again) if item["level"] == "error"
                and item["id"] in (COLUMNS, f"{PART}.target.extra")]
    texts = {item["id"]: item["text"]
             for item in data_changes(problem, again)}
    assert "data.options" not in texts and AHEAD not in texts
    assert texts[COLUMNS] == (
        "「使えるデータの列はどれですか」: action_2_dx、action_2_dy、"
        "action_2_grip など 4 個を追加"
    )
    assert settings(overlay_data(problem, again, keep=True)) == settings(
        again
    )


@pytest.mark.parametrize("cameras, materials", [
    (("top",), ["image", "series"]), ((), ["trajectory"]),
])
def test_steps_are_asked(
    tmp_path: Path, cameras: tuple, materials: list[str]
) -> None:
    """
    実演の記録を入れたときだけ, 1 度に出す行動の歩数を聞く. 答えて読み直すと,
    その歩数で入れたのと同じ問題の設定になり, 答えを消すと 1 歩に戻る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cameras: tuple
        カメラの名前
    materials: list[str]
        入力データ

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records", cameras)
    empty = robot_problem(materials)
    single = attach_data(empty, records)
    for problem, asked in ((empty, False), (single, True)):
        found = {item["id"]: item for item in questions(problem)}[AHEAD]
        assert found["applies"] is asked
        assert (found["kind"], found["ask"]) == ("number", True)
        assert stale_reading(problem) == []

    early = answer(single, AHEAD, 4)
    assert stale_reading(early) == [AHEAD]
    again = reread_data(early)
    whole = attach_data(empty, records, options={"chunk": 4})
    assert settings(again) == settings(whole)
    assert get_value(whole, AHEAD) == 4 and stale_reading(again) == []
    assert get_value(again, f"{PART}.target.extra") == action_names(4)[1:]

    # 別に読んで重ねても同じ. 答えを消すと 1 歩に戻る
    assert settings(overlay_data(empty, whole)) == settings(whole)
    back = answer(again, AHEAD, None)
    assert stale_reading(back) == [AHEAD]
    assert settings(reread_data(back)) == settings(single)

    # 別の場所の記録に入れ替えても, 答えた歩数で読む
    other = attach_data(again, write_records(tmp_path / "other", cameras))
    assert stale_reading(other) == []
    assert get_value(other, "information.columns") == get_value(
        again, "information.columns"
    )


@pytest.mark.parametrize("steps", [0, 2.5])
def test_wrong_steps_are_told(tmp_path: Path, steps: float) -> None:
    """
    1 以上の整数でない歩数では読み直さず, 直すように伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: float
        答えた歩数

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records")
    problem = answer(robot_problem(["trajectory"], records), AHEAD, steps)
    assert stale_reading(problem) == []
    assert [item["message"] for item in check(problem)
            if item["id"] == AHEAD] == [
        "1 度に出す行動の歩数は 1 以上の整数にしてください。"
    ]


def test_unread_steps_are_told(tmp_path: Path) -> None:
    """
    歩数を答えてからデータを読み直すまでは, 答えと違う歩数の方策を書き出さない.
    読み直すように伝え, 答え方の案内は出さない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records")
    single = finished(robot_problem(["trajectory"], records, steps=1))
    early = answer(single, AHEAD, 4)
    text = ("データは、1 度に 1 歩分の行動を出す形で読み込んであります。4 歩分に"
            "するには、データを読み直してください。")
    assert [(item["level"], item["message"]) for item in check(early)
            if item["id"] == AHEAD] == [("error", text)]
    told = form_support(early)["next"]
    assert text in told and ahead_hint(True) not in told
    with pytest.raises(ValueError, match="読み直してください"):
        make_project(early, tmp_path / "early")

    again = reread_data(early)
    assert AHEAD not in [item["id"] for item in check(again)]
    make_project(again, tmp_path / "again")
    readme = (tmp_path / "again/README.md").read_text(encoding="utf-8")
    assert "正解はその時刻から 4 歩分の行動" in readme

    # 答えを消した後も, 読み直すまでは同じ
    back = answer(again, AHEAD, None)
    assert any("1 歩分にするには" in item["message"] for item in check(back))


def test_too_many_steps_are_told(tmp_path: Path) -> None:
    """
    多すぎる歩数では読み直さず, 問いの答えをいくつ以下にするかを伝える.
    画面に無い読み込みの設定の名前は出さない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    limits = pytest.importorskip("ml_eda.demonstrations")
    assert MAX_ACTIONS == limits.MAX_ACTIONS
    most = MAX_ACTIONS // len(ACTION)
    records = write_records(tmp_path / "records")
    problem = robot_problem(["trajectory"], records)
    assert stale_reading(answer(problem, AHEAD, most)) == [AHEAD]
    problem = answer(problem, AHEAD, most + 1)
    assert stale_reading(problem) == []
    assert [item["message"] for item in check(problem)
            if item["id"] == AHEAD] == [
        f"1 歩の行動が {len(ACTION)} 個なので、1 度に出す行動の歩数は {most} 以下"
        "にしてください。"
    ]

    # 別の記録に入れ替えたときの, ML-EDA のエラー
    with pytest.raises(ValueError, match=f"歩数を {most} 以下") as caught:
        attach_data(problem, write_records(tmp_path / "other"))
    assert f"問い「{AHEAD_TITLE}」" in str(caught.value)
    assert "読み込みの設定" not in str(caught.value)


def test_options_follow_the_loader(start: dict, tmp_path: Path) -> None:
    """
    表から数値の配列に読み方が替わるときは, 新しい読み方に無い設定を外して
    読み, 外したことを伝える. 配列の列 (場所や値の範囲) の変化は伝えない

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_waves(tmp_path / "waves.npz")
    table = attach_data(start, source, options={"key": "x"})
    early = answered(table, {
        "keeps": ["answers"], "materials": ["signal"], "shapes": ["value"],
        "clues": ["labels"]
    })
    again = reread_data(early)
    assert get_value(again, "data.loader") == "array_file"
    texts = [item["text"] for item in data_changes(early, again)]
    assert texts == ["データの読み方: 表 → 数値の配列",
                     "読み方の設定の「配列の名前」: x → 指定なし"]

    # 答えで選んでいた列が無くなれば伝える. 残っている列は伝えない
    chosen = answered(early, {"target.column": "x0"})
    chosen["information"]["known"] = ["x1", "x2", "x3", "x4", "path"]
    texts = [item["text"] for item in data_changes(
        chosen, reread_data(chosen)
    )]
    assert texts[2:] == [
        "目的変数に選んでいた「x0」は、データに無くなりました。",
        "「予測の時点で分かっている列はどれですか」で選んでいた"
        "「x1」「x2」「x3」など 4 個は、データに無くなりました。",
    ]

    # 入力データを答え直せば, 表に戻る
    back = reread_data(answered(again, {"materials": ["table"]}))
    assert get_value(back, "data.loader") == "npy"


def options_text(before: dict, after: dict) -> str:
    """
    読み方の設定だけが変わったときに, 画面に出す文を返す関数

    Parameters
    ----------
    before: dict
        前の設定
    after: dict
        今の設定

    Returns
    ----------
    text: str
        文
    """
    problems = [new_problem("試し"), new_problem("試し")]
    for problem, options in zip(problems, (before, after)):
        problem["data"] = {"options": options}
    changes = data_changes(*problems)
    assert [item["id"] for item in changes] == ["data.options"]

    return changes[0]["text"]


def test_option_keys_are_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    ML-EDA の読み方の設定は, 内部のキーと決まった値ではなく日本語の名前で
    伝える. 名前か値を画面の言葉で書けなければ, 変わったことだけを伝える

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        ML-EDA を読み込めないときの再現

    Returns
    ----------
    None
    """
    eda = pytest.importorskip("ml_eda")
    keys = {key for entry in eda.describe_loaders()
            for key in entry["options"]}
    assert {"time_column", "input_axis", "chunk"} <= keys

    # まとめる歩数と目標の写真のカメラは, 使う人が問いで答えたものなので伝えない
    keys -= {"chunk", "goal"}
    values = {"kind": ["table"], "input_axis": ["none", "first", "last"],
              "target_axis": ["none", "first", "last"],
              "episode_end": ["repeat", "drop"], "cameras": ["none", "上"]}
    for key in keys:
        name = eda.OPTION_NAMES[key]
        for value in [*values.get(key, ["値"]), 3, True, ["値", 2]]:
            for text in (options_text({key: value}, {}),
                         options_text({}, {key: value})):
                assert text.startswith(f"読み方の設定の「{name}」: ")
                assert not re.search("[A-Za-z_=]", text), text

    # 2 つ以上なら並べる. 変わらない設定は書かない
    assert options_text(
        {"time_column": "d", "sep": ";"},
        {"target": "y", "input_axis": "first", "sep": ";"}
    ) == ("読み方の設定の「日時の列」: d → 指定なし、"
          "「正解の配列」: 指定なし → y、"
          "「入力のチャンネルの軸」: 指定なし → 先頭")

    # 名前の無い設定, 条件から作る列のような辞書, 見えない文字, ML-EDA が無いとき
    told = "読み方の設定が変わりました。"
    for options in ({"unknown_key": 1}, {"derive": [{"name": "x"}]},
                    {"sep": "\t"}, {"key": "x", "unknown_key": 1}):
        assert options_text(options, {}) == told
    monkeypatch.setitem(sys.modules, "ml_eda", None)
    assert options_text({"key": "x"}, {}) == told


def test_nested_answers_are_not_spelled_out(start: dict) -> None:
    """
    辞書の答えは, 内部のキーを並べずに変わったことだけを伝える. 並びの順だけが
    変わったときと, 選択肢の並びも画面の言葉で伝える

    Parameters
    ----------
    start: dict
        問題の設定

    Returns
    ----------
    None
    """
    before = answered(start, {"role": "predict", "target.kind": "column"})
    before = answer(before, COLUMNS, ["a", "b"])
    after = answer(before, COLUMNS, ["b", "a"])
    after = answered(after, {"materials": ["table", "text"]})
    after = answer(after, "action.decision",
                   {"type": "quantity", "under_cost": 1})
    texts = {item["id"]: item["text"]
             for item in data_changes(before, after)}
    assert texts[COLUMNS] == (
        "「使えるデータの列はどれですか」: 順番だけが変わりました。"
    )
    assert texts[f"{PART}.materials"].endswith("」: 表、テキスト を追加")
    assert texts["action.decision"].endswith("」が変わりました。")


def test_nothing_to_read_is_told(start: dict, tmp_path: Path) -> None:
    """
    データを入れていないときと, 場所が消えたときは, 読み直せないと伝える

    Parameters
    ----------
    start: dict
        問題の設定
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="データを入れていない"):
        reread_data(start)
    source = write_table(tmp_path / "sales.csv")
    problem = attach_data(start, source)
    source.unlink()
    with pytest.raises(ValueError):
        reread_data(problem)
