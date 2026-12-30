"""
写真と一緒に置いた表の, 文字の日時で前後の行を区切れ, 読めない値や読み方の決まら
ない値は, 学習の前に伝えることを確認するテスト
"""
from pathlib import Path
from typing import Iterable

import pandas as pd
import pytest

from ml_quest import apply_recipe, column_kinds, recipe_from
from ml_quest.compose_guide import known_names
from ml_quest.compose_role import compose_faults, compose_notes
from test_compose_camera_rows import near_problem, write_runs
from test_compose_motion import finished
from test_compose_rows import train
from test_compose_training import TRAINING

# 1 枚ごとに明るさが 3 ずつ上がる写真で, 次の行が次の時刻の写真かを確認する式
CLOCKED = {
    "names": """次の写真: image の次の行, 回 ごと, 時刻 で区切る
E: モデル image -> 1
今 = mean(reshape(image, -1, 432), dim=1)
次 = mean(reshape(次の写真, -1, 432), dim=1)""",
    "terms": "明るさ: mse(E(image)[:, 0], 次)",
    "measures": "進み: max(abs(次 - 今 - 3 / 255))",
    "uses": "今の明るさ: 今"
}


def write_clocks(
    root: Path, form: str, changed: Iterable[str] = (), padded: bool = True
) -> Path:
    """
    写真ごとの表の時刻を, 文字の日時にしたフォルダを書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    form: str
        日時の書き方 (回ごとに 1 日, 1 枚ごとに 1 分ずつ進む)
    changed: Iterable[str] = ()
        始めの行から順に, 書いた日時の代わりに入れる文字
    padded: bool = True
        写真の名前の数字の桁をそろえるか

    Returns
    ----------
    folder: Path
        写真のフォルダ
    """
    root.mkdir(exist_ok=True)
    folder = write_runs(root, padded)
    table = pd.read_csv(folder / "metadata.csv")
    times = [
        f"{pd.Timestamp(2026, 12, 1 + run, 10, place // 9):{form}}"
        for run, place in zip(table["回"], table["時刻"])
    ]
    changed = [*changed]
    table["時刻"] = [*changed, *times[len(changed):]]
    table.to_csv(folder / "metadata.csv", index=False)

    return folder


@pytest.mark.parametrize(("form", "changed", "read", "shown"), [
    ("%Y-%m-%d %H:%M:%S", [], "ISO8601", "2026-12-01 10:00:00"),
    ("%Y:%m:%d %H:%M:%S", [], "%Y:%m:%d %H:%M:%S", "2026-12-01 10:00:00"),
    # 初めの値だけではどちらにも読めても, 13 日のある列なら日が先と決まる
    ("%d/%m/%Y %H:%M", ["01/12/2026 09:00", "13/12/2026 09:00"],
     "%d/%m/%Y %H:%M", "2026-12-01 09:00:00"),
    # 数字だけの列は, 年月日か, 秒まで続けた形のときだけ日時とみなす. 欠けた値の
    # ある列を書き出した表では, 小数になる
    ("%Y%m%d", [], "%Y%m%d", "2026-12-01"),
    ("%Y%m%d%H%M%S.0", ["20261201100000.0", None], "%Y%m%d%H%M%S",
     "2026-12-01 10:00:00")
])
def test_written_clocks_are_read(
    form: str, changed: list, read: str, shown: str, tmp_path: Path
) -> None:
    """
    日時の書き方が 1 つに決まれば区切れ, どう読むかを名前の一覧に出し, 同じ読み方
    を手順に残す
    """
    folder = write_clocks(tmp_path, form, changed)
    problem = near_problem(tmp_path, folder, **CLOCKED)
    assert problem["data"]["shapes"]["時刻"]["clock"]["format"] == read
    assert compose_faults(problem) == compose_notes(problem) == []
    [text] = [item["text"] for item in known_names(problem)
              if item["name"] == "時刻"]
    assert f"」を {shown} と読みます。" in text
    assert "「, 時刻 で区切る」に書けます" in text
    recipe = recipe_from(problem)["recipe"]
    assert recipe["steps"][0] == {
        "op": "cast", "columns": ["時刻"], "to": "datetime", "format": read
    }
    assert apply_recipe(problem, recipe)["conflicts"] == []


@pytest.mark.parametrize(("form", "changed", "told"), [
    ("%Y-%m-%d %H:%M", ["不明", "2026-12-01 10:01", "なし"],
     "時刻 の 2 件は、日時として読めません (初めは「不明」)。ほかの値は、「2026"
     "-12-01 10:01」を 2026-12-01 10:01:00 のように読んでいます。"),
    ("%d/%m/%Y", [], "「01/12/2026」は、2026-12-01 とも 2026-01-12 とも読めます。"),
    ("%Y-%m-%dT%H:%M:%S", ["2026-12-01T10:00:00+09:00"],
     "時差の付いた日時 (「2026-12-01T10:00:00+09:00」など) と、付かない日時 "),
    ("%Y-%m-%d %H:%M", ["2026-12-01 10:00", "0001", "なし"],
     "時刻 の 2 件は、日時として読めません (初めは「0001」)。"),
    ("%H%M", ["不明"], "時刻 の 1 件は、数として読めません (初めは「不明」)。"),
    ("%d 日目", [], "時刻 の列は、日時として読めていません。")
])
def test_unread_clocks_are_told(
    form: str, changed: list, told: str, tmp_path: Path
) -> None:
    """
    読めない値, 日と月のどちらが先か決まらない値, 時差の付いた値と付かない値の混
    ざりは, 学習の前に値の例と一緒に伝える. 読み方は一覧に出さない
    """
    folder = write_clocks(tmp_path, form, changed)
    problem = near_problem(tmp_path, folder, **CLOCKED)
    [(_, text)] = compose_faults(problem)
    assert told in text
    assert "元の表 (metadata.csv など)" in text
    assert "データを入れ直してください。" in text
    assert not any("で区切る" in item["text"] for item in known_names(problem)
                   if item["name"] == "時刻")


@pytest.mark.parametrize("form", ["%H%M", "%d%H%M", "0%H%M", "%Y%m%d%H"])
def test_plain_numbers_are_not_dates(form: str, tmp_path: Path) -> None:
    """
    年月日や秒まで続けた日時でない数字だけの列は, 年とみなさず, 数のまま時刻に使う
    """
    problem = near_problem(tmp_path, write_clocks(tmp_path, form), **CLOCKED)
    assert "clock" not in problem["data"]["shapes"]["時刻"]
    assert compose_faults(problem) == []
    assert recipe_from(problem)["recipe"]["steps"][0]["to"] == "float"


@pytest.mark.parametrize("texts", [
    ("-3", "-2", "-1"), ("-3.0", "-2.5", "-2.0"), ("-300.5", "-299.5"),
    ("1013.1", "1013.5", "1013.12"), ("-20261130", "0"), ("-0.0", "20261130")
])
def test_signed_or_split_numbers_are_not_dates(
    texts: tuple[str, ...], tmp_path: Path
) -> None:
    """
    負の数や小数の列 (ロボットの関節の角度や, 気圧など) があってもデータを読め, 紀元前
    の年や, 年と月とはみなさず, 数のまま使う
    """
    problem = near_problem(tmp_path, write_clocks(
        tmp_path, "%M.5", texts
    ), **CLOCKED)
    trait = problem["data"]["shapes"]["時刻"]
    assert trait["cast"] == "float" and "clock" not in trait
    [text] = [item["text"] for item in known_names(problem)
              if item["name"] == "時刻"]
    assert "と読みます。" not in text
    assert recipe_from(problem)["recipe"]["steps"][0]["to"] == "float"


@pytest.mark.parametrize(("form", "times"), [
    ("%Y%m%d", ("20261129", "20261130", "20261201", "20261202")),
    ("%Y%m%d%H%M%S.0", ("20261201100058.0", "20261201100059.0",
                        "20261201100100.0", None))
])
def test_carried_numbers_stay_in_a_run(
    form: str, times: tuple, tmp_path: Path
) -> None:
    """
    数字だけの日時は, 月や分が替わる所でも続いた組になる. 式の値にも使うときは, 数
    のままにする
    """
    folder = write_clocks(tmp_path, form, times)
    problem = near_problem(tmp_path, folder, **CLOCKED)
    assert compose_faults(problem) == []
    dated, near, *_ = recipe_from(problem)["recipe"]["steps"]
    frame = pd.DataFrame({
        "時刻": times, "回": "0", "path": ["0", "1", "2", "3"]
    })
    steps = pytest.importorskip("ml_eda").STEPS
    for step in (dated, {**near, "columns": ["path"]}):
        frame = steps[step["op"]].apply(frame, step, {})
    assert frame["path_next1"].tolist()[:2] == ["1", "2"]
    assert (frame["path_next1"][2] == "3") == (times[3] is not None)

    used = near_problem(tmp_path / "used", folder, **{
        **CLOCKED, "measures": "時: mean(時刻)"
    })
    assert compose_faults(used) == []
    assert recipe_from(used)["recipe"]["steps"][0]["to"] == "float"


def test_class_names_are_not_clocks(tmp_path: Path) -> None:
    """
    クラスの名前を時刻の列として書いたら, 「ごと」の書き方を伝える
    """
    image = pytest.importorskip("PIL.Image")
    for name in ("動画0", "動画1"):
        (tmp_path / "clips" / name).mkdir(parents=True)
        for step in range(3):
            image.new("RGB", (12, 12), (step, step, step)).save(
                tmp_path / "clips" / name / f"{step}.png"
            )
    problem = near_problem(tmp_path, tmp_path / "clips", **{
        **CLOCKED, "names": CLOCKED["names"].replace("回 ごと, 時刻", "label")
    })
    [(_, text)] = compose_faults(problem)
    assert "label は、クラスの名前です。" in text
    assert "「, label ごと」と書いて" in text


def test_clocks_are_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    日時の数が, 番号を付ける種類の数の上限を超えても, 写真の名前の順が違うときに
    その列で区切る書き方を伝え, 名前の一覧にも出す
    """
    monkeypatch.setattr(column_kinds, "MAX_NAMES", 20)
    folder = write_clocks(tmp_path, "%Y-%m-%d %H:%M", padded=False)
    names = CLOCKED["names"].replace(", 時刻 で区切る", "")
    problem = near_problem(tmp_path, folder, **{**CLOCKED, "names": names})
    assert problem["data"]["shapes"]["時刻"]["text"] is True
    [(_, note)] = compose_notes(problem)
    assert "「, 時刻 で区切る」も書き足して" in note
    [text] = [item["text"] for item in known_names(problem)
              if item["name"] == "時刻"]
    assert "「2026-12-01 10:00」を 2026-12-01 10:00:00 と読みます。" in text

    split = near_problem(tmp_path / "split", folder, **CLOCKED)
    assert compose_faults(split) == compose_notes(split) == []


def test_train_reads_written_clocks(tmp_path: Path) -> None:
    """
    日が先の文字の日時でも, 学習に渡る次の写真は, 次の時刻の写真になる. 学習の後
    に渡す写真の日時も, どちらにも読める日付だけでも, 同じ読み方で読む
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    folder = write_clocks(tmp_path, "%d/%m/%Y %H:%M",
                          ["30/11/2026 10:00", "30/11/2026 10:01"])
    table = pd.read_csv(folder / "metadata.csv")
    table.sample(frac=1, random_state=0).to_csv(folder / "metadata.csv",
                                                index=False)
    problem = near_problem(tmp_path, folder, **{
        **CLOCKED, "uses": "次の明るさ: 次"
    })
    _, measures = train(finished(problem), tmp_path, "trainer.epochs=1")
    assert measures["進み"] == pytest.approx(0, abs=1e-6)

    # 日が替わる所をまたぐ 1 分ごとの写真. 月が先に読むと, 1 か月空いて組にならない
    times = pd.date_range("2026-12-01 23:57", periods=6, freq="min")
    fresh = write_clocks(tmp_path / "fresh", "%d/%m/%Y %H:%M", [
        f"{time:%d/%m/%Y %H:%M}" for _ in range(6) for time in times
    ])
    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    result = inference.predict(bundle, str(fresh))
    held = (result["status"] == "ok").tolist()
    assert held == [True, True, True, True, True, False] * 6
