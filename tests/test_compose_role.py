"""
役割「式で組み立てる」の問いと案内と, 後ろの段階に渡す値と, 書き出すファイル
を確認するテスト (学習は test_compose_training.py)
"""

import ast
from pathlib import Path
import re
from typing import Optional
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml

from composed import FORMULAS, composed, shop_problem
from ml_quest import (
    COMPOSE, OWN, answer, apply_recipe, attach_data, check, data_changes,
    describe, example_problem, form_support, get_value, handoff,
    inspect_data, is_composed, make_project, new_problem, project_error,
    questions, recipe_from, record_project, reread_data, skeleton_type,
    stale_reading
)
from ml_quest import compose_role
from ml_quest.compose import can_stop_early
from ml_quest.compose_length import EPOCH_LIMITS, epoch_count
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_names import trait_text
from ml_quest.compose_role import compose_faults, compose_notes, read_composed
from ml_quest.compose_skeleton import (
    START_RIVAL, TRIAL_RIVAL, compose_readme, file_name
)
from ml_quest.questions import PART

# 式を書く問い
KEYS = [f"{PART}.compose.{name}" for name in FIELDS]

# データを使わない課題
FREE = [
    name for name in FORMULAS
    if name not in ("squeeze", "inverse", "stores", "waves", "halves", "scene",
                    "hologram")
]


def table(root: Path) -> Path:
    """
    場所と時刻と温度の表を書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    path = root / "records.csv"
    rows = [index / 60 for index in range(60)]
    pd.DataFrame({
        "場所": rows, "時刻": rows[::-1], "温度": [row ** 2 for row in rows],
        "計器": ["A", "B"] * 30
    }).to_csv(path, index=False)

    return path


def test_formulas_are_asked_only_when_composed() -> None:
    """
    式の問いは, この役割を選んだときだけ聞き, テンプレートのための問いは聞かない
    """
    problem = answer(answer(new_problem("x"), "issue.kind", "build"),
                     "ml.use", True)
    for role, expected in (("predict", False), (COMPOSE, True), (OWN, False)):
        chosen = answer(problem, f"{PART}.role", role)
        asked = {item["id"] for item in questions(chosen) if item["applies"]}
        assert (set(KEYS) <= asked) == expected, role
        assert (f"{PART}.target.source" in asked) == (role == "predict")
        assert is_composed(chosen) == expected


def test_results_are_asked_after_formulas() -> None:
    """
    学習の後に見る値の 2 つの問いは, 式の問いの次に, 同じ節で順に聞く. 必須の問
    いの無い節に置くと, 画面が問わないまま書き出しへ進むため
    """
    problem = composed("heat")
    for key in KEYS[2:]:
        problem = answer(problem, key, None)
    items = [item for item in questions(problem) if item["applies"]]
    start = [item["id"] for item in items].index(KEYS[0])
    found = items[start:start + 5]
    assert [item["id"] for item in found] == [*KEYS, f"{PART}.baseline"]
    assert {item["section"] for item in found} == {5}
    assert [item["id"] for item in found
            if item["ask"] and not item["answered"]] == KEYS[2:]


@pytest.mark.parametrize("name", FREE)
def test_free_problem_skips_data_stage(name: str) -> None:
    """
    式だけで決まる課題は, 学習・評価の段階だけで進み, 直す所が無い. 学習するモデ
    ルと, 学習の後に使う値がある課題は, 推論の段階にも進む
    """
    problem = composed(name)
    assert check(problem) == []
    assert project_error(problem) is None
    assert skeleton_type(problem) == "compose"
    needs = handoff(problem)["needs"]
    assert [part for part, need in needs.items() if need["needed"]] == [
        "train", *["infer"] * (name == "heat")
    ]
    assert "手元のデータを使わない" in needs["data"]["reason"]
    with pytest.raises(ValueError, match="手元のデータを使わない"):
        recipe_from(problem)


def test_written_formulas_are_described() -> None:
    """
    要約の文には, 書いた式をそのまま出す
    """
    text = "\n".join(describe(composed("cart")))
    assert "小さくするもの: 「力: dt * sum(f^2)」" in text
    assert "守る条件: 「着く: 10 * (pos[-1] = 1)」「止まる:" in text
    assert "学習のコード: 書いた式から書き出す" in text


def test_wrong_formula_stops_before_export(tmp_path: Path) -> None:
    """
    式を間違えたときは, 書き出す前に, その問いの直す所として伝える
    """
    problem = answer(composed("heat"), KEYS[1],
                     "方程式: d(u, t) = K * d(u, x, x)")
    found = [item for item in check(problem) if item["level"] == "error"]
    assert [item["id"] for item in found] == [KEYS[1]]
    assert found[0]["message"].startswith("1 行目「方程式: ")
    assert "K という名前がありません" in found[0]["message"]
    assert "先にデータを入れてください" in found[0]["message"]
    with pytest.raises(ValueError, match="K という名前がありません"):
        make_project(problem, tmp_path / "project")
    assert not (tmp_path / "project").exists()


def test_own_role_points_to_formulas() -> None:
    """
    合うテンプレートは無いを選んだ問題では, 式で組み立てる道を伝える
    """
    problem = answer(composed("heat"), f"{PART}.role", OWN)
    message = project_error(problem)
    assert message is not None and "「式で組み立てる」を選ぶと" in message


def test_way_to_formulas_is_told() -> None:
    """
    最適化や方程式の課題を持つ人が, 機械学習を使うかの問いで止まらず, テンプレートが無い
    と言われた後も, 式を書けばよいと分かる
    """
    for kind in ("decide", "build", "learn"):
        problem = answer(new_problem("x"), "issue.kind", kind)
        texts = {item["id"]: item for item in questions(problem)}
        assert re.search("方程式(?:を解|の中の数)", texts["ml.use"]["help"])
        assert "使うものと式を書けば" in texts["ml.use"]["help"]

    # 使わないと答えた後も, 答えを変えるようには勧めず, 道だけを伝える
    declined = answer(problem, "ml.use", False)
    texts = {item["id"]: item for item in questions(declined)}
    assert texts["ml.reason"]["applies"]
    assert "式を書いて解くこともできます" in texts["ml.reason"]["help"]

    problem = answer(problem, "ml.use", True)
    texts = {item["id"]: item for item in questions(problem)}
    labels = {item["value"]: item["label"]
              for item in texts[f"{PART}.keeps"]["choices"]}
    assert "方程式の解" in labels["solution"]
    for name, value in (("keeps", "solution"), ("materials", "rules"),
                        ("shapes", "field"), ("clues", "formula")):
        problem = answer(problem, f"{PART}.{name}", [value])
    assert form_support(problem)["text"].startswith(
        "良し悪しを数の式で書けるなら、「式で組み立てる」で学習のコードを書き出せます。"
    )


@pytest.mark.parametrize("line, row", [
    ("誤差: norm(u - exact)", True), ("誤差: norm(uu)", False)
])
def test_missing_name_can_be_written(
    line: str, row: bool, tmp_path: Path
) -> None:
    """
    無い名前には, 式で使うものに行を足せばよいことを先に伝え, 案内した書き方で
    通る. 近い名前のある書き間違いには勧めない. データを入れた後は, 入れるように
    言わない

    Parameters
    ----------
    line: str
        結果の確認に使う値の行
    row: bool
        行を足すように伝えるか
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    problem = answer(composed("heat"), KEYS[2], line)
    given = attach_data(problem, table(tmp_path))
    for item, asked in ((problem, True), (given, False)):
        texts = [found["message"] for found in check(item)
                 if found["id"] == KEYS[2]]
        assert len(texts) == 1 and "という名前がありません。" in texts[0]
        assert ("「式で使うもの」に、この名前の行を足して" in texts[0]) is row
        assert ("先にデータを入れてください" in texts[0]) is asked
        written = re.findall("「(exact[:=] ?.*?|exact = .*?)」", texts[0])
        assert len(written) == 2 * row
        for added in written:
            names = f"{FORMULAS['heat'][0].strip()}\n{added}"
            left = [found["message"] for found in check(
                answer(item, KEYS[0], names)
            ) if found["level"] == "error"]
            assert not [text for text in left
                        if "名前がありません" in text or "読めません" in text]


def test_written_examples_can_be_read() -> None:
    """
    欄の説明に出る書き方は, そのまま書いて通る
    """
    texts = {item["id"]: item["help"] for item in questions(composed("heat"))
             if item["id"] in KEYS}
    rows = {key: re.findall("「([^「」]*?[:=][^「」]*)」", text)
            for key, text in texts.items()}
    assert "cost: 3, 5, 8" in rows[KEYS[0]]
    assert "始め: u(x, 0) = sin(pi * x)" in rows[KEYS[1]]
    added = [row for row in rows[KEYS[2]] if row.startswith("exact = ")]
    problem = answer(composed("heat"), KEYS[0], "\n".join([
        "x, t: 0..1", "D: 0.1", "u: モデル x, t -> 1", "cost: 3, 5, 8", *added
    ]))
    problem = answer(problem, KEYS[1], "\n".join([
        "方程式: d(u, t) = D * d(u, x, x)", "始め: u(x, 0) = sin(pi * x)"
    ]))
    problem = answer(problem, KEYS[2], "\n".join([
        *(row for row in rows[KEYS[2]] if "exact)" in row),
        "費用 (安いほど良い): sum(cost)"
    ]))
    assert len(added) == 1 and "norm(exact)" in get_value(problem, KEYS[2])
    assert project_error(problem) is None


@pytest.mark.parametrize("name", FREE)
def test_project_files(name: str, tmp_path: Path) -> None:
    """
    書き出すのは config, 学習のスクリプト, README で, 使わない部品は入らない
    """
    problem = composed(name)
    project = tmp_path / "project"
    written = make_project(problem, project)
    assert {"README.md", "configs/default/train.yaml", "train.py"} <= set(
        written
    )
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    script = (project / "train.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert max(len(line) for line in script.splitlines()) <= 79
    learned = "networks" in config
    assert learned == (
        name in ("heat", "spring", "beam", "film", "average", "complex",
                 "antenna", "quantum")
    )
    # モデルの無い課題でも, 式の計算に ML-ModelControl を使う. 学習の後に使う
    # 値があれば, 推論パッケージも作る
    bundled = "make_inference(cfg, experiment)" in script
    assert bundled == (name == "heat")
    assert config["requires"] == ["modelcontrol"] + ["inference"] * bundled
    assert ("ml_modelcontrol" in script) == learned
    assert "ml_eda" not in script and "data" not in config

    # 求める値だけの課題は, 途中で止まらない大きさの学習率. 使わない値に数の
    # モデルを合わせる課題と, 方程式と守る条件だけの課題は, 数のモデルの目安. 試
    # しながら探す課題には, 学習率が無い
    if name in ("tour", "crew", "pack", "count"):
        assert "optimizer" not in config
    else:
        numbers = name in ("complex", "antenna", "heat", "spring", "beam",
                           "quantum")
        rate = config["optimizer"]["params"]["lr"]
        assert rate == (0.003 if numbers else 0.001 if learned else 0.02)
        assert ("rate_guide" in config) == numbers

    # README には, 書いた式と, 結果のどこを見て何を変えるか
    readme = (project / "README.md").read_text(encoding="utf-8")
    for text in FORMULAS[name]:
        assert text.strip() in readme
    for title in ("## 書いた式", "## 結果のどこを見るか",
                  "## 直すときに変える所"):
        assert title in readme


def test_written_model_is_kept(tmp_path: Path) -> None:
    """
    書き出すときにモデルの定義も書く. 手で直した定義は, 書き出し直しても残す
    """
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    problem, project = composed("heat"), tmp_path / "project"
    assert "models/u.yaml" in make_project(problem, project)
    place = project / "models" / "u.yaml"
    assert modelcontrol.validate(place) == []
    place.write_text("name: 手で直した定義\n", encoding="utf-8")
    assert "models/u.yaml" not in make_project(problem, project,
                                               overwrite=True)
    assert "手で直した定義" in place.read_text(encoding="utf-8")


def test_table_problem(tmp_path: Path) -> None:
    """
    表の列は, 名前をそのまま式で使える. レシピは目的変数を決めず, 式で使わな
    い列を落とす
    """
    pytest.importorskip("ml_eda")
    problem = composed("inverse", table(tmp_path), tmp_path / "copies")
    names = next(item for item in questions(problem) if item["id"] == KEYS[0])
    assert names["help"].endswith(
        "入れたデータで使える名前: 場所、時刻、温度、計器 (種類ごとの番号。0: A、"
        "1: B)。"
    )
    assert handoff(problem)["needs"]["data"]["needed"] is True
    recipe = recipe_from(problem)["recipe"]
    assert recipe["task"] == "none" and "target" not in recipe
    assert recipe["steps"] == [{"op": "drop_columns", "columns": ["計器"]}]

    # 式で使う列を消すレシピと, 検証用の分割の無いレシピは直す所
    assert apply_recipe(problem, recipe)["conflicts"] == []
    for change, words in (
        ({"steps": [{"op": "drop_columns", "columns": ["温度"]}]}, "温度"),
        ({"split": {"method": "none"}}, "検証用の分割がありません"),
    ):
        found = apply_recipe(problem, {**recipe, **change})["conflicts"]
        assert [item["level"] for item in found] == ["error"]
        assert words in found[0]["message"]

    # データの場所と, 式の名前から列の名前への表を config に書く
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert config["data"]["names"] == {"場所": "場所", "時刻": "時刻",
                                       "温度": "温度"}
    assert record_project(problem, project)["project"]["dataset"] == str(
        (project / config["data"]["dataset"]).resolve()
    )
    assert "steps" not in config["compose"]


def test_all_rows_decide_one_answer(tmp_path: Path) -> None:
    """
    モデルの無い課題は, 表の全ての行を使って答えを決める. 分割を求めず, 分割
    したデータセットでも, 学習のスクリプトが合わせて使う
    """
    pytest.importorskip("ml_eda")
    path = tmp_path / "stores.csv"
    pd.DataFrame({"店": list("ABCD") * 10, "横": range(40),
                  "縦": range(40), "量": [1, 2] * 20}).to_csv(path, index=False)
    problem = composed("stores", path, tmp_path / "copies")
    start = recipe_from(problem)
    assert start["recipe"]["split"] == {"method": "none"}
    assert any("分けません" in note for note in start["notes"])
    assert not any("標準化" in note for note in start["notes"])
    assert apply_recipe(problem, start["recipe"])["conflicts"] == []

    # 更新の回数は, データを使わない課題と同じ決め方
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert "batch_size" not in config["data"]
    assert config["compose"]["steps"] > 0
    script = (project / "train.py").read_text(encoding="utf-8")
    assert "given=tensors" in script and '"valid"' not in script
    assert max(len(line) for line in script.splitlines()) <= 79

    # README の手順と, 比べる相手
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "分割しないで" in readme and "検証用の分割を必ず" not in readme
    assert TRIAL_RIVAL in readme


def test_same_formulas_are_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    画面は, 答えが変わるたびに, 確認と問いの一覧を続けて呼ぶ. その間に同じ式を
    読むのは 1 回だけ. 答えを直したら読み直す
    """
    problem = composed("layout")
    reader = Mock(wraps=compose_role.read_written)
    monkeypatch.setattr(compose_role, "read_written", reader)
    compose_role.packed_reading.cache_clear()
    for _ in range(2):
        check(problem)
        questions(problem)
    assert reader.call_count == 1

    changed = answer(problem, KEYS[1], "近さ: mean(dist(q))")
    assert "q という名前がありません" in compose_faults(changed)[0][1]
    assert compose_faults(problem) == []
    assert reader.call_count == 2


def test_kept_reading_is_not_rewritten() -> None:
    """
    読んだ行を呼び出した側が書き換えても, 次に読んだ結果は変わらない
    """
    problem = composed("layout")
    first, second = read_composed(problem), read_composed(problem)
    assert first == second and first is not second
    first.unknowns["p"]["shape"][0] = 3
    first.lines.clear()
    first.faults.append(None)
    assert read_composed(problem) == second


def test_changed_data_is_read_again(tmp_path: Path) -> None:
    """
    式が同じでも, データを入れ替えたときと, 使う列を変えたときは, 前に読んだ結
    果を返さない
    """
    pytest.importorskip("ml_eda")
    problem = shop_problem(tmp_path, 8)
    assert compose_faults(problem) == []

    # 縦の列の無い表に入れ替え, 元の表に戻す
    path = tmp_path / "short.csv"
    pd.DataFrame({"横": [2, 8, 5], "量": [3, 3, 3]}).to_csv(path, index=False)
    swapped = attach_data(problem, path)
    assert "縦 という名前がありません" in compose_faults(swapped)[0][1]
    assert compose_faults(problem) == []

    # 使う列だけを変えた設定. 同じ辞書をその場で書き換えても, 読み直す
    problem["information"]["columns"].remove("縦")
    assert "縦 という名前がありません" in compose_faults(problem)[0][1]
    problem["information"]["columns"].append("縦")
    assert compose_faults(problem) == []


def test_changed_shape_is_read_again(tmp_path: Path) -> None:
    """
    入れた配列の 1 件の形の記録が変わると, 式が同じでも, 合わない所を伝え直す
    """
    pytest.importorskip("ml_eda")
    path = tmp_path / "waves.npy"
    np.save(path, np.zeros((12, 4, 6), dtype="float32"))
    problem = answer(composed("hologram", path, tmp_path / "copies"),
                     KEYS[0], "W: 求める 6 x 2")
    problem = answer(problem, KEYS[1], "小さく: mean((array @ W)^2)")
    problem = answer(problem, KEYS[2], None)
    problem = answer(problem, KEYS[3], None)
    assert compose_faults(problem) == compose_notes(problem) == []
    problem["data"]["shapes"]["array"]["shape"][-1] = 5
    assert "行列の積 @ で計算できません" in str(
        compose_faults(problem) + compose_notes(problem)
    )


def test_moved_axes_are_told(tmp_path: Path) -> None:
    """
    時刻 x 関節 x 座標の配列は, 座標を先頭に移して読む. ファイルの軸の順で書いた式
    の大きさが合わなければ, 今の軸の順も伝える
    """
    pytest.importorskip("ml_eda")
    path = tmp_path / "motion.npy"
    np.save(path, np.random.default_rng(0).random((12, 24, 15, 3), "float32"))
    problem = composed("hologram", path, tmp_path / "copies")
    for key, text in zip(KEYS, (
        "E: モデル array -> 8\nD: モデル 8 -> 24 x 15 x 3\n作った = D(E(array))\n"
        "骨 = 作った[:, :, 1:] - array[:, :, 1:]",
        "差: mse(作った, array)\n骨の差: mean(骨^2)", None, None
    )):
        problem = answer(problem, key, text)
    sentences = [text for _, text in compose_faults(problem)]
    told = ("array は、ファイルの 24 x 15 x 3 の最後の軸を先頭に移して、3 x 24 x "
            "15 の順で読んでいます。")
    assert len(sentences) == 2 and all(
        "大きさが違うので計算できません。" in text for text in sentences
    )

    # 同じ配列の文は, 初めの行だけに足す. 式を書く欄の説明にも出す
    assert [told in text for text in sentences] == [True, False]
    assert trait_text(problem["data"]["shapes"]["array"]) == (
        " (3 x 24 x 15、ファイルの 24 x 15 x 3 の最後の軸を先頭に移した順)"
    )

    # 今の軸の順で書くと, 直す所が無くなる
    names = ("E: モデル array -> 8\nD: モデル 8 -> 3 x 24 x 15\n"
             "作った = D(E(array))\n骨 = 作った[:, :, :, 1:] - array[:, :, :, 1:]")
    assert compose_faults(answer(problem, KEYS[0], names)) == []


def test_rewritten_formulas_keep_the_reading(tmp_path: Path) -> None:
    """
    データを入れた後に式を書き直しても, データの読み方は変わらないので, 読み
    直しを勧めず, 読み直しても変わる項目が無い
    """
    pytest.importorskip("ml_eda")
    problem = composed("inverse", table(tmp_path), tmp_path / "copies")
    for text in (FORMULAS["inverse"][0], "D: 求める 1, 0..1", "D: 求める ("):
        changed = answer(problem, KEYS[0], text.strip())
        assert stale_reading(changed) == []
        assert data_changes(changed, reread_data(changed)) == []


def test_letter_columns_are_told(tmp_path: Path) -> None:
    """
    式で使う列が, どの行も違う文字の列なら, 学習を始める前に, そのままでは使えな
    いことと, 公開の文のモデルに渡す書き方を伝える
    """
    pytest.importorskip("ml_eda")
    source = table(tmp_path)
    frame = pd.read_csv(source)
    frame["計器"] = [f"{index} 番目の記録" for index in range(len(frame))]
    frame.to_csv(source, index=False)
    problem = composed("inverse", source, tmp_path / "copies")
    for used, words in (("温度", []), ("計器", ["計器"])):
        chosen = answer(problem, KEYS[1], (
            f"記録との差: mse(u(場所, 時刻), {used})\n"
            "方程式: d(u, t) = D * d(u, x, x)"
        ))
        found = [item["message"] for item in inspect_data(chosen)["findings"]
                 if item["id"] == KEYS[0]]
        assert len(found) == len(words)
        assert all(f"式では T({word}) と書きます" in message
                   for word, message in zip(words, found))


def test_rival_matches_ml_found() -> None:
    """
    README に書く比べる相手は, ML-Found が選ぶものと同じ. モデルか座標がある
    課題と, 式ごとに動かすものを分けた課題は, 学習する前の状態と比べる
    """
    assert TRIAL_RIVAL in compose_readme(composed("layout"))
    assert START_RIVAL in compose_readme(composed("heat"))
    for names, terms in (
        ("x: 0..1\np: 求める 3", "a: mean((p[0] + p[1] * x + p[2])^2)"),
        ("p: 求める 3\nq: 求める 3",
         "a (p だけ): sum(p * q)\nb (q だけ): -sum(p * q)"),
    ):
        problem = composed("layout")
        for key, text in zip(KEYS, (names, terms, None, None)):
            problem = answer(problem, key, text)
        assert project_error(problem) is None
        assert START_RIVAL in compose_readme(problem)


def test_readme_tells_what_to_change() -> None:
    """
    README には, 式の重みの決め方と, 結果が良すぎるときに見る所を書く. 条件を
    守らせる強さを自動で決めないモデルの課題では, 重みを上げるように書く
    """
    bound = compose_readme(answer(composed("heat"), KEYS[1], (
        "方程式: d(u, t) = D * d(u, x, x)\n上限: u <= 1"
    )))
    assert "その条件の重みを 10 倍にする" in bound
    assert "`… / 0.0003 >= 1` と書く" in bound
    assert "守る条件の書き忘れを疑う" in bound and "starts" not in bound

    # 条件だけの課題に, 無い式の重みを上げるようには書かない
    assert "小さくする式の重みを 10 倍にする" not in bound

    # 決まった数として扱う値を使う課題では, 小さくする式と一緒に書いた条件の強
    # さも自動で決めない
    fixed = compose_readme(answer(composed("heat"), KEYS[1], (
        "差: mean((u - stop(u))^2)\n上限: u <= 1"
    )))
    assert "その条件の重みを 10 倍にする" in fixed
    assert "小さくする式の重みを 10 倍にする" in fixed

    # 条件の無い課題に, 条件を破った量の説明を書かない
    matrix = compose_readme(composed("matrix"))
    assert "その重みを 10 倍にする" in matrix and "破った量" not in matrix


def test_readme_of_data_tells_fitted_terms(tmp_path: Path) -> None:
    """
    データでモデルを学習する課題の README では, 測った値に合わせる条件の強さは自
    動で上がらないことを書く. 値だけを求める課題では, 毎回全ての行を使い, どの条
    件の強さも学習の前に決まるので, データの無い課題と同じことを書く
    """
    pytest.importorskip("ml_eda")
    data = tmp_path / "stores.csv"
    rows = {name: [1.0, 2.0, 3.0] for name in ("横", "縦", "量")}
    pd.DataFrame(rows).to_csv(data, index=False)
    problem = composed("stores", data, tmp_path / "copies")
    direct = compose_readme(problem)
    assert "条件に `weight` は書かない" in direct
    assert "の行に「, 始め 16 通り」と書き足して書き出し直す" in direct
    for part, text in (("names", "f: モデル 横 -> 1"),
                       ("terms", "小さく: mean(f(横)^2)\n合わせる: f(横) = 量"),
                       ("measures", None), ("uses", None)):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    fitted = compose_readme(problem)
    assert "学習しながら, 守れていない分だけ自動で上がる" in fitted
    assert "自動では上がらない条件: 1 件ごとにデータと等しくする条件" in fitted
    for text in (direct, fitted):
        assert "重みを 10 倍" not in text
    assert "starts" not in fitted


def test_readme_of_direct_values_keeps_weights() -> None:
    """
    値だけを求める課題の README では, 条件の重みを上げるようには書かず, 学習の
    長さと始めの値を試す数を先に変えるように書く
    """
    for name in ("layout", "cart", "arm", "transport", "column"):
        text = compose_readme(composed(name))
        assert "条件に `weight` は書かない" in text
        assert "重みを 10 倍" not in text and "両辺を比べる値で" not in text
        assert "`trainer.epochs` を 3 倍にする. まだ超えていれば, " in text
        assert text.count("始めの値を試す数を増やす (増やし方は下)") == 2
        assert "の行に「, 始め 16 通り」と書き足して書き出し直す" in text
        assert "`compose` の `starts` を 16 にする" in text
        assert "`worst_share`" in text and "守る条件の書き忘れを疑う" in text

    # 小さくする式が 2 つ以上なら, その間の優先の決め方も書く
    weighed = "その式どうしの重みの比で決める"
    layout = composed("layout")
    assert weighed not in compose_readme(layout)
    layout = answer(layout, KEYS[1], (
        "近さ: mean(dist(p))\n中央: sum(p^2)\n間隔: dist(p) >= 1"
    ))
    assert weighed in compose_readme(layout)


def test_readme_offers_starts_only_when_usable() -> None:
    """
    始めの値を何通りも試すことは, ML-Found が受け取らない課題では勧めない. 始め
    の値を全て決めた課題と, 式ごとに動かすものを分けた課題がこれに当たる
    """
    for names, terms in (
        ("p: 求める 3, 始め 1", "a: sum(p^2)\nb: sum(p) = 1"),
        ("p: 求める 3\nq: 求める 3",
         "a (p だけ): sum(p * q)\nb (q だけ): -sum(p * q)\nc: sum(p) = 1"),
    ):
        problem = composed("layout")
        for key, text in zip(KEYS, (names, terms, None, None)):
            problem = answer(problem, key, text)
        assert project_error(problem) is None
        text = compose_readme(problem)
        assert "条件に `weight` は書かない" in text
        assert "`trainer.epochs` を 3 倍にする. それでも超えるなら" in text
        assert "starts" not in text and "通り」" not in text

    # 試しながら探す課題は, いつも多くの答えを比べている
    for name in ("tour", "crew", "pack", "count"):
        text = compose_readme(composed(name))
        assert "試す回数" in text
        assert "starts" not in text and "始めの値を試す" not in text


@pytest.mark.parametrize(("name", "rows", "able"), [
    # 値だけを直接求める課題
    ("phase", None, True), ("stiffness", None, True),
    ("narrow", None, True), ("layers", None, True),
    # 守る条件, 学習の進み具合, 試しながら探す課題, モデル
    ("layout", None, False), ("cart", None, False),
    ("valley", None, False), ("tour", None, False), ("heat", None, False),
    # 式ごとに動かすものを分けた課題と, 途中の量で stop を使う課題
    ("layout", ("p: 求める 3\nq: 求める 3",
                "a (p だけ): sum(p * q)\nb (q だけ): -sum(p * q)"), False),
    ("layout", ("p: 求める 3\n目標 = stop(p) + 1", "a: sum((p - 目標)^2)"),
     False),
    # 更新のたびに引き直す乱数と, 1 度だけ引く乱数
    ("layout", ("p: 求める 3\n揺れ = normal(64, 3)",
                "a: mean((p + 揺れ - 1)^2)"), False),
    ("layout", ("p: 求める 3\n揺れ: normal(64, 3)",
                "a: mean((p + 揺れ - 1)^2)"), True)
])
def test_stops_early_only_when_total_tells_goodness(
    name: str, rows: Optional[tuple[str, str]], able: bool, tmp_path: Path
) -> None:
    """
    値だけを直接求める課題では, 良くならなくなったら途中で終わるように書き出し,
    見え方を README に書く. 値が止まって見えた後に良くなる課題には書かない

    Parameters
    ----------
    name: str
        課題の名前
    rows: Optional[tuple[str, str]]
        書き直す「式で使うもの」と「小さくするものと、守る条件」
    able: bool
        途中で終えてよい課題か
    tmp_path: Path
        書き出す場所

    Returns
    ----------
    None
    """
    problem = composed(name)
    if rows is not None:
        for key, text in zip(KEYS, (*rows, None, None)):
            problem = answer(problem, key, text)
    assert project_error(problem) is None
    make_project(problem, tmp_path / name)
    config = yaml.safe_load(
        (tmp_path / name / "configs/default/train.yaml")
        .read_text(encoding="utf-8")
    )
    told = "「Early Stopping」の行に出る" in compose_readme(problem)
    assert told is able
    assert config["trainer"].get("early_stopping") == (
        {"use": True, "patience": 30} if able else None
    )


@pytest.mark.parametrize(("names", "terms", "able"), [
    # 表の全ての行を毎回使うので, 合計は揺れない
    ("倉庫: 求める 2, 0..100",
     "距離: mean(量 * sqrt((横 - 倉庫[0])^2 + (縦 - 倉庫[1])^2))", True),
    # 1 件ごとに求める値も, 毎回全ての行を使う
    ("直し: 求める 件ごと", "ずれ: mean((直し - 量[:, 0])^2)", True),
    # 守る条件, 更新のたびに引き直す乱数, 学習するモデル
    ("倉庫: 求める 2, 0..100",
     "距離: mean((横 - 倉庫[0])^2 + (縦 - 倉庫[1])^2)\n北: 倉庫[1] >= 10",
     False),
    ("倉庫: 求める 1, 0..100\n揺れ = normal(3, 1)",
     "距離: mean((横 + 揺れ - 倉庫[0])^2)", False),
    ("f: モデル 横 -> 1", "差: mse(f(横), 量)", False)
])
def test_stops_early_on_whole_data(
    names: str, terms: str, able: bool, tmp_path: Path
) -> None:
    """
    データがあっても, 毎回全ての行から値を直接求める課題では, 良くならなくなった
    ら途中で終わるように書き出す. 小分けに渡すと合計が揺れるので, 途中で終えない

    Parameters
    ----------
    names: str
        「式で使うもの」
    terms: str
        「小さくするものと、守る条件」
    able: bool
        途中で終えてよい課題か
    tmp_path: Path
        表を書く場所

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    data = tmp_path / "stores.csv"
    pd.DataFrame({name: [1.0, 2.0, 3.0] for name in ("横", "縦", "量")}).to_csv(
        data, index=False
    )
    problem = composed("stores", data, tmp_path / "copies")
    for key, text in zip(KEYS, (names, terms, None, None)):
        problem = answer(problem, key, text)
    assert project_error(problem) is None
    make_project(problem, tmp_path / "made")
    config = yaml.safe_load(
        (tmp_path / "made/configs/default/train.yaml")
        .read_text(encoding="utf-8")
    )
    told = "「Early Stopping」の行に出る" in compose_readme(problem)
    assert told is able
    assert config["trainer"].get("early_stopping") == (
        {"use": True, "patience": 30} if able else None
    )

    # 同じ式でも, 小分けに渡すなら途中で終えない
    reading = read_composed(problem)
    assert can_stop_early(reading, False) is able
    assert can_stop_early(reading, True) is False


def test_readme_tells_numbered_images() -> None:
    """
    日本語の名前と, 大文字と小文字だけが違う名前の図は, 番号の名前で残るこ
    とを README に書く. 名前のまま残る課題には書かない
    """
    told = "名前を番号に替えて保存する"
    assert told not in compose_readme(composed("cart"))
    assert told not in compose_readme(composed("heat"))
    for old, new in (("vel", "速さ"), ("pos", "VEL")):
        problem = composed("cart")
        for key, text in zip(KEYS, FORMULAS["cart"]):
            problem = answer(problem, key, text.replace(old, new))
        assert project_error(problem) is None
        assert told in compose_readme(problem)


def test_search_runs_longer(tmp_path: Path) -> None:
    """
    求める値だけの課題は, モデルのある課題より学習率を大きく, 更新の回数を多
    くする (1 回の更新が軽く, 短いと守る条件のある課題で届かないため)
    """
    configs = []
    for name in ("layout", "heat"):
        make_project(composed(name), tmp_path / name)
        configs.append(yaml.safe_load(
            (tmp_path / name / "configs/default/train.yaml")
            .read_text(encoding="utf-8")
        ))
    layout, heat = configs
    assert layout["trainer"]["epochs"] > heat["trainer"]["epochs"]
    assert layout["compose"]["steps"] == heat["compose"]["steps"]
    rates = [item["optimizer"]["params"]["lr"] for item in configs]
    assert rates[0] > rates[1]


@pytest.mark.parametrize(("names", "guess", "own"), [
    # モデルと一緒に求める値. 平均を追うモデルがあっても同じ
    ("f: モデル x -> 1\n癖: 求める 3, -5..5", "f(x) + 癖[0]", True),
    ("f: モデル x -> 1\ng: モデル x -> 1, f を 0.01 で追う\n癖: 求める 3",
     "f(x) + 0.1 * g(x) + 癖[0]", True),
    # モデルだけ, 求める値だけ
    ("f: モデル x -> 1", "f(x)", False),
    ("癖: 求める 3, -5..5", "癖[0] + 癖[1] * x", False)
])
def test_values_beside_models_have_their_own_rate(
    tmp_path: Path, names: str, guess: str, own: bool
) -> None:
    """
    モデルと一緒に求める値は, モデルに合う小さい学習率では動ききらないので, 求め
    る値だけの学習率を書く. 結果を見て変える所として, README にも書く
    """
    problem = composed("heat")
    for key, text in zip(KEYS, (
        f"x: 0..1\n{names}", f"合わせる: mean(({guess} - x)^2)",
        f"ずれ: mean(abs({guess} - x))", f"予想 (x と並べる): {guess}"
    )):
        problem = answer(problem, key, text)
    make_project(problem, tmp_path / "project")
    written = (tmp_path / "project/configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    config = yaml.safe_load(written)
    models = "models" in config["compose"]
    assert config["compose"].get("unknown_lr") == (0.02 if own else None)
    # モデルだけのときは, 数のモデルの目安
    rate = 0.001 if own else 0.003 if models else 0.02
    assert config["optimizer"]["params"]["lr"] == rate
    readme = (tmp_path / "project/README.md").read_text(encoding="utf-8")
    assert ("`compose` の `unknown_lr` で決める" in readme) == own
    assert ("# unknown_lr は, 求める値だけの学習率" in written) == own
    assert "# 1 件ごとに求める値は" not in written


def test_config_tells_the_rate_of_values_for_each_row(tmp_path: Path) -> None:
    """
    1 件ごとに求める値は, ML-Found が件の渡し方から学習率を決めるので, そのことを
    config に書く
    """
    pytest.importorskip("ml_eda")
    data = tmp_path / "stores.csv"
    rows = {name: [1.0, 2.0, 3.0] for name in ("横", "縦", "量")}
    pd.DataFrame(rows).to_csv(data, index=False)
    problem = composed("stores", data, tmp_path / "copies")
    for key, text in zip(KEYS, (
        "z: 求める 件ごと 2\nG: モデル z -> 1", "合わせる: mse(G(z), 量)", None, None
    )):
        problem = answer(problem, key, text)
    make_project(problem, tmp_path / "project")
    written = (tmp_path / "project/configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    assert yaml.safe_load(written)["compose"]["unknown_lr"] == 0.02
    assert "# 1 件ごとに求める値は, 件を小分けに渡すとき" in written


def test_model_files_ignore_case() -> None:
    """
    大文字と小文字だけが違うモデルも, 定義のファイルを分ける (同じファイルと
    して扱う OS で, 片方の定義を上書きしない)
    """
    assert file_name("F", []) == "models/F.yaml"
    assert file_name("f", ["models/F.yaml"]) == "models/f_2.yaml"
    assert file_name("速さ", ["models/F.yaml"]) == "models/速さ.yaml"


def test_epochs_follow_rows() -> None:
    """
    データを使う学習の長さは, 件数が違っても更新の回数がそろうように決める
    """
    least, most = EPOCH_LIMITS
    assert epoch_count(10) == most and epoch_count(10 ** 6) == least
    assert least < epoch_count(5000) < epoch_count(500) < most


def test_templates_do_not_change() -> None:
    """
    テンプレートで書き出す問題は, 式の道に入らない
    """
    problem = example_problem("総菜を作る量")
    assert not is_composed(problem)
    assert skeleton_type(problem) == "column"
