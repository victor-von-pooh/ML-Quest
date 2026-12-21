import os
from pathlib import Path

import pytest
import yaml

from ml_quest import (
    EXAMPLES, PART_TYPES, QUESTIONS, REPOSITORY_FOLDER, add_part, answer,
    apply_recipe, apply_type, attach_data, check, example_problem, get_value,
    list_repository_problems, load_problem, make_project, part_type,
    question_table, questions, read_repository_problem, recipe_from,
    record_project, save_problem
)
from ml_quest.check import check_keys
from test_apply import umbrella_triage
from test_parts import umbrella_problem
from test_policy import policy_problem

# 課題, 指標, 比べる相手, 型だけを書いた問題のファイル
SHORT_FILE = """\
name: 音声認識の誤り
issue:
  owner: 研究室
  pain: 音声認識の誤りが多い
  kpi:
    name: 文字誤り率
    better: lower
ml:
  use: true
  parts:
    - type: classification
      baseline: 今のモデルの文字起こし
"""

# 書いた問いの答え (段の中の場所は ml.parts.0)
SHORT_ANSWERS = {
    "issue.owner": "研究室", "issue.pain": "音声認識の誤りが多い",
    "issue.kpi.name": "文字誤り率", "issue.kpi.better": "lower",
    "ml.use": True, "ml.parts.0.baseline": "今のモデルの文字起こし",
}

# クラス分類の型で入る答え
CLASSIFICATION_ANSWERS = {
    "ml.parts.0.role": "predict", "ml.parts.0.unit": "row",
    "ml.parts.0.output": "class", "ml.parts.0.target.source": "column",
    "ml.parts.0.method": "scratch", "ml.parts.0.target.kind": "column",
    "ml.parts.0.task": "classification",
}


def write_problem(root: Path, name: str, text: str) -> Path:
    """
    合成のリポジトリの ml-studio ディレクトリに問題のファイルを書く関数

    Parameters
    ----------
    root: Path
        リポジトリのディレクトリ
    name: str
        ファイルの名前
    text: str
        ファイルの中身

    Returns
    ----------
    path: Path
        書いたファイル
    """
    # ml-studio が無ければ作ってから書く
    folder = root / REPOSITORY_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")

    return path


def key_ids(problem: dict) -> list[str]:
    """
    書き間違いの確認の項目の場所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    keys: list[str]
        書き間違いの確認の項目の場所の並び
    """
    # 書き間違いの確認だけ
    keys = [item["id"] for item in check_keys(problem)]

    return keys


def test_short_file_answers_written_and_typed(tmp_path: Path) -> None:
    """
    課題, 指標, 比べる相手, 型だけを書いたファイルを読むと, 書いた問いと
    型で入る問いは答えた状態になり, 残りは答えていない問いとして出る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 書いた答えと型の答え
    write_problem(tmp_path, "asr.yaml", SHORT_FILE)
    problem = read_repository_problem(tmp_path, "asr.yaml")
    assert problem["format_version"] == 3
    assert problem["name"] == "音声認識の誤り"
    answered = {**SHORT_ANSWERS, **CLASSIFICATION_ANSWERS}
    for key, value in answered.items():
        assert get_value(problem, key) == value, key
    state = part_type(problem, 0)
    assert state["value"] == "classification"
    assert state["chosen"] is True
    assert state["changed"] == []

    # 問いの並びでは, 書いた問いと型の問いは答えた状態, 残りは答えていない
    listed = {item["id"]: item for item in questions(problem)}
    for key in answered:
        assert listed[key]["answered"] is True, key
    for key in ("issue.current", "action.what", "verification.success",
                "ml.parts.0.target.column", "ml.parts.0.what"):
        assert listed[key]["answered"] is False, key
    missing = {item["id"] for item in check(problem)
               if item["level"] == "error"}
    assert "issue.current" in missing
    assert not missing & set(answered)
    assert key_ids(problem) == []


def test_written_answer_wins_over_type(tmp_path: Path) -> None:
    """
    段に型と一緒に書いた答えが, 型の答えより優先されることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 型の答えの作り方を, 書いた答えで替える
    text = SHORT_FILE + "      method: finetune\n"
    write_problem(tmp_path, "a.yaml", text)
    problem = read_repository_problem(tmp_path, "a.yaml")
    assert get_value(problem, "ml.parts.0.method") == "finetune"
    assert get_value(problem, "ml.parts.0.task") == "classification"
    assert part_type(problem, 0)["changed"] == ["ml.parts.0.method"]


def test_defaults_for_version_and_name(tmp_path: Path) -> None:
    """
    format_version と名前の無いファイルを今のバージョンで読み, 名前を
    ファイルの名前から付け, 書いたバージョンは load_problem と同じ決まりで
    読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # バージョンと名前の無いファイル
    write_problem(tmp_path, "churn.yml", "issue:\n  owner: 店長\n")
    problem = read_repository_problem(tmp_path, "churn.yml")
    assert problem["format_version"] == 3
    assert problem["name"] == "churn"
    assert list(problem)[:4] == ["format_version", "name", "created_at",
                                 "updated_at"]

    # バージョン 1 は移し, 新しいバージョンはエラー
    write_problem(tmp_path, "old.yaml",
                  "format_version: 1\nml:\n  task: regression\n")
    assert get_value(read_repository_problem(tmp_path, "old.yaml"),
                     "ml.parts.0.task") == "regression"
    write_problem(tmp_path, "newer.yaml", "format_version: 99\n")
    with pytest.raises(ValueError):
        read_repository_problem(tmp_path, "newer.yaml")


def test_relative_sources_become_absolute(tmp_path: Path) -> None:
    """
    相対パスのデータの場所が, リポジトリの直下を基準に絶対パスになる
    ことを, 段に分けた問題の段の中のデータの場所でも確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 問題の上のデータの場所
    root = tmp_path / "repo"
    write_problem(root, "a.yaml", "data:\n  source: data/train.csv\n")
    problem = read_repository_problem(root, "a.yaml")
    expected = os.path.normpath(str(root.absolute() / "data" / "train.csv"))
    assert get_value(problem, "data.source") == expected

    # 段の中のデータの場所と, 絶対パスのまま残る場所
    text = """\
ml:
  use: true
  parts:
    - id: 天気
      data:
        source: ./weather/../weather.csv
    - id: 傘
      data:
        source: /srv/umbrella.csv
"""
    write_problem(root, "b.yaml", text)
    problem = read_repository_problem(root, "b.yaml")
    assert get_value(problem, "ml.parts.0.data.source") == os.path.normpath(
        str(root.absolute() / "weather.csv")
    )
    assert get_value(problem, "ml.parts.1.data.source") == "/srv/umbrella.csv"


def test_typos_are_reported_with_keys(tmp_path: Path) -> None:
    """
    書き間違えたキーと選択肢に無い値と知らない型が, キーと一緒に確認の
    warning に出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 書き間違えた課題のキー, 選択肢に無い指標の向き, 知らない段の項目と型
    text = """\
isue:
  owner: 店長
issue:
  kpi:
    name: 廃棄の損
    better: smaller
ml:
  use: true
  parts:
    - type: forcasting
      taks: forecasting
"""
    write_problem(tmp_path, "a.yaml", text)
    problem = read_repository_problem(tmp_path, "a.yaml")
    found = {item["id"]: item for item in check(problem)
             if item["level"] == "warning"}
    assert "isue" in found
    assert "issue の書き間違い" in found["isue"]["message"]
    assert "smaller" in found["issue.kpi.better"]["message"]
    assert "lower、higher" in found["issue.kpi.better"]["message"]
    assert "ml.parts.0.task の書き間違い" in found["ml.parts.0.taks"][
        "message"
    ]
    assert "forcasting" in found["ml.parts.0.type"]["message"]
    for item in found.values():
        assert item["message"].endswith("。")

    # 知らない型の答えは入れず, 読み込みは止めない
    assert get_value(problem, "ml.parts.0.role") is None


def test_existing_errors_are_not_repeated() -> None:
    """
    既に error で知らせている選択肢に無い値は, 書き間違いの warning を
    重ねて出さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 役割の選択肢に無い値は error だけ
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"][0]["role"] = "predic"
    found = [item for item in check(problem)
             if item["id"] == "ml.parts.0.role"]
    assert [item["level"] for item in found] == ["error"]
    assert "ml.parts.0.role" in key_ids(problem)


def test_former_part_type_is_reported(tmp_path: Path) -> None:
    """
    後ろに段がある段に書いた, 前の段に置けない型が確認に出て, 答えが
    入らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 段目にアップリフトモデリング
    text = """\
ml:
  use: true
  parts:
    - id: 効果
      type: uplift
    - id: 配る
      type: classification
"""
    write_problem(tmp_path, "a.yaml", text)
    problem = read_repository_problem(tmp_path, "a.yaml")
    assert get_value(problem, "ml.parts.0.role") is None
    assert get_value(problem, "ml.parts.1.task") == "classification"
    assert "ml.parts.0.type" in key_ids(problem)


def test_screen_problems_have_no_key_findings(tmp_path: Path) -> None:
    """
    例の課題と画面で作った形の問題 (段に分けた問題, 型, 方策, 記録) を
    書き出して読んでも, 書き間違いの確認が 1 つも出ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 例の課題と, 画面の答えで作った問題
    problems = [example_problem(name) for name in EXAMPLES]
    problems += [umbrella_problem(), umbrella_triage(), policy_problem(),
                 apply_type(add_part(example_problem("解約の引き止め"),
                                     "次の段"), 1, None)]
    chained = umbrella_problem()
    chained["ml"]["parts"][0]["project"] = {"path": "/work/project"}
    chained["origin"] = "/work/problems/umbrella/problem.yaml"
    chained["origin_part"] = "天気"
    problems.append(chained)

    # 書き出して読んだ問題も
    for index, problem in enumerate(problems):
        assert key_ids(problem) == [], index
        saved = tmp_path / f"saved{index}"
        save_problem(problem, saved)
        assert key_ids(load_problem(saved)) == [], index


def test_attached_problem_has_no_key_findings(tmp_path: Path) -> None:
    """
    データを入れ, レシピを反映し, 学習のプロジェクトを書き出して記録した
    問題でも, 書き間違いの確認が出ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 総菜の例の列を持つ表
    pytest.importorskip("ml_eda")
    pd = pytest.importorskip("pandas")
    rows = [{"date": f"2026-01-{day:02d}", "store": store, "item": item,
             "sales": day % 7 + 1, "temperature_forecast": 10.0,
             "promo": 0, "customers": 100}
            for day in range(1, 29) for store in ("a", "b")
            for item in ("x", "y")]
    source = tmp_path / "sozai.csv"
    pd.DataFrame(rows).to_csv(source, index=False)

    # データ, レシピ, 書き出しの記録
    problem = attach_data(example_problem("総菜を作る量"), str(source),
                          copy_to=str(tmp_path / "copies"))
    problem = apply_recipe(problem, recipe_from(problem)["recipe"])[
        "problem"
    ]
    project = tmp_path / "project"
    make_project(problem, project)
    problem = record_project(problem, project)
    save_problem(problem, tmp_path / "saved")
    for path in (tmp_path / "saved", project):
        assert key_ids(load_problem(path)) == [], path


def test_list_repository_problems(tmp_path: Path) -> None:
    """
    ml-studio の直下の問題のファイルが, 場所, 名前, 読めない理由と一緒に
    名前の順で並び, ml-studio が無いリポジトリでは空になることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # ml-studio が無いリポジトリ
    root = tmp_path / "repo"
    root.mkdir()
    assert list_repository_problems(root) == []

    # 名前のあるファイル, 無いファイル, 読めないファイル, 読まないファイル
    write_problem(root, "b.yml", "issue:\n  owner: 店長\n")
    write_problem(root, "a.yaml", SHORT_FILE)
    write_problem(root, "c.yaml", "issue: [\n")
    write_problem(root, "d.yaml", "- 並び\n")
    write_problem(root, "notes.txt", "name: 読まない\n")
    write_problem(root, ".hidden.yaml", "name: 隠したファイル\n")
    (root / REPOSITORY_FOLDER / "sub").mkdir()
    write_problem(root, "sub/e.yaml", "name: 中のディレクトリ\n")
    items = list_repository_problems(str(root))
    folder = (root / REPOSITORY_FOLDER).absolute()
    assert [item["path"] for item in items] == [
        str(folder / name) for name in ("a.yaml", "b.yml", "c.yaml",
                                        "d.yaml")
    ]
    assert [item["name"] for item in items] == ["音声認識の誤り", None,
                                                None, None]
    assert [item["error"] is None for item in items] == [True, True, False,
                                                         False]
    assert [item["file"] for item in items] == ["a.yaml", "b.yml",
                                                "c.yaml", "d.yaml"]
    assert items[2]["error"] == (
        "c.yaml の 2 行目の 1 文字目のあたりが YAML の書き方になって"
        "いません。"
    )
    assert items[3]["error"].endswith("。")


def test_question_table_matches_questions() -> None:
    """
    手引きの表が問いの表から作られ, 段の問いの場所の番号を伏せることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 問いの並びの全てと, 段に分けた問題だけの問い
    rows = question_table()
    keys = [row["key"] for row in rows]
    assert len(keys) == len(set(keys))
    assert keys[:len(QUESTIONS)] == [
        question["id"].replace("ml.parts.0.", "ml.parts.N.")
        for question in QUESTIONS
    ]
    assert {"ml.parts.N.id", "ml.parts.N.from", "ml.parts.N.current",
            "action.part"} <= set(keys)
    assert not any("ml.parts.0" in key for key in keys)

    # 行の中身 (選ぶ問い, はいかいいえ, 文)
    by_key = {row["key"]: row for row in rows}
    better = by_key["issue.kpi.better"]
    assert better["section"] == 2
    assert better["required"] is True
    assert better["choices"] == [{"value": "lower", "label": "小さいほど良い"},
                                 {"value": "higher",
                                  "label": "大きいほど良い"}]
    assert [item["value"] for item in by_key["ml.use"]["choices"]] == [
        True, False
    ]
    assert by_key["issue.pain"]["choices"] == []
    assert by_key["ml.parts.N.role"]["section_title"] == "機械学習の役割"
    assert [item["value"] for item in by_key["ml.parts.N.type"]["choices"]] \
        == [*[item["value"] for item in PART_TYPES], "manual"]
    yaml.safe_dump(rows, allow_unicode=True)


def test_type_keeps_non_dict_parent(tmp_path: Path) -> None:
    """
    型を書いた段で, 型の答えの途中の親が辞書でない値なら, 元の値を残して
    形の error が出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解 (target) を文字で書いた段
    text = "ml:\n  parts:\n    - type: classification\n      target: y\n"
    write_problem(tmp_path, "a.yaml", text)
    problem = read_repository_problem(tmp_path, "a.yaml")
    assert get_value(problem, "ml.parts.0.target") == "y"
    assert get_value(problem, "ml.parts.0.task") == "classification"
    found = [item for item in check(problem)
             if item["id"] == "ml.parts.0.target"]
    assert [item["level"] for item in found] == ["error"]
    assert "辞書にしてください" in found[0]["message"]


def test_chained_keys_in_single_part(tmp_path: Path) -> None:
    """
    段が 1 つの問題の段の中に書いた, 段に分けた問題だけの項目が, どこに
    書けばよいかの文と一緒に出て, データの場所を直さないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 段の中の data, information, project, from, current
    text = """\
ml:
  use: true
  parts:
    - role: predict
      data:
        source: data/train.csv
      information:
        known: [a]
      project:
        path: /work/project
      from: []
      current:
        type: lag
"""
    write_problem(tmp_path, "a.yaml", text)
    problem = read_repository_problem(tmp_path, "a.yaml")
    assert get_value(problem, "ml.parts.0.data.source") == "data/train.csv"
    found = {item["id"]: item["message"] for item in check_keys(problem)}
    assert found["ml.parts.0.data"] == (
        "ml.parts.0.data は使いません。段が 1 つなら、data は問題の直下に"
        "書いてください。"
    )
    assert "information は問題の直下" in found["ml.parts.0.information"]
    assert "project は問題の直下" in found["ml.parts.0.project"]
    assert "2 段目から" in found["ml.parts.0.from"]
    assert "action.current" in found["ml.parts.0.current"]


def test_refuses_names_outside(tmp_path: Path) -> None:
    """
    ml-studio の直下のファイルの名前でないものと, リポジトリの外を指す
    リンクを断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 区切り, .., 拡張子の違う名前, 無い名前
    root = tmp_path / "repo"
    write_problem(root, "a.yaml", "name: 中\n")
    (tmp_path / "outside.yaml").write_text("name: 外\n", encoding="utf-8")
    for name in ("../../outside.yaml", "sub/a.yaml", "..", "a.txt",
                 "missing.yaml", "", ".a.yaml"):
        with pytest.raises(ValueError):
            read_repository_problem(root, name)

    # 外を指すリンクは読まず, 中を指すリンクは読む
    folder = root / REPOSITORY_FOLDER
    (folder / "out.yaml").symlink_to(tmp_path / "outside.yaml")
    (folder / "in.yaml").symlink_to(folder / "a.yaml")
    with pytest.raises(ValueError, match="リポジトリの外"):
        read_repository_problem(root, "out.yaml")
    assert read_repository_problem(root, "in.yaml")["name"] == "中"
    items = {item["file"]: item for item in list_repository_problems(root)}
    assert "リポジトリの外" in items["out.yaml"]["error"]

    # ml-studio そのものが外を指すリンクなら一覧は空
    other = tmp_path / "other"
    other.mkdir()
    (other / REPOSITORY_FOLDER).symlink_to(folder)
    assert list_repository_problems(other) == []
    with pytest.raises(ValueError, match="リポジトリの外"):
        read_repository_problem(other, "a.yaml")


def test_refuses_aliases_and_large_files(tmp_path: Path) -> None:
    """
    エイリアスを使ったファイルと大きすぎるファイルを, 日本語の文で断る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # エイリアス
    write_problem(tmp_path, "a.yaml",
                  "issue:\n  owner: &x 店長\naction:\n  who: *x\n")
    with pytest.raises(ValueError, match="4 行目でエイリアス"):
        read_repository_problem(tmp_path, "a.yaml")

    # 大きすぎるファイル
    write_problem(tmp_path, "b.yaml", "#" * (1024 * 1024 + 1))
    with pytest.raises(ValueError, match="1 MB まで"):
        read_repository_problem(tmp_path, "b.yaml")


def test_written_stamps_become_text(tmp_path: Path) -> None:
    """
    手で書いた時刻が YAML の日付の型でも文字になり, 書いた問題を保存して
    読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日付と時刻の型
    text = "created_at: 2026-12-01\nupdated_at: 2026-12-02T10:00:00+09:00\n"
    write_problem(tmp_path, "a.yaml", text)
    problem = read_repository_problem(tmp_path, "a.yaml")
    assert problem["created_at"] == "2026-12-01"
    assert problem["updated_at"].startswith("2026-12-02T")
    assert all(isinstance(problem[key], str)
               for key in ("created_at", "updated_at"))
