import copy
from pathlib import Path

import pytest
import yaml

from ml_quest import (
    METHOD_NAMES, METHODS, add_part, answer, check, describe,
    example_problem, handoff, load_problem, make_project, project_error,
    questions, save_problem, skeleton_type
)
from ml_quest.examples import EXAMPLES

# 役割の場所
PART = "ml.parts.0"

# 選べない作り方 (学習しない作り方) と, 案内の文に入る言葉
RETIRED = {
    "rule": ("「規則」", "「使わない」", "機械学習を使わない比べる相手"),
    "pretrained": ("「既製のモデルをそのまま」", "重みを元に学ぶ作り方",
                   "答えは使いません"),
}


def old_problem(name: str, method: str) -> dict:
    """
    見本の作り方を, 選べない作り方に書き換えた古い問題の設定を作る関数

    answer は選択肢に無い値を断るので, 手で書いたファイルと同じく直に書く

    Parameters
    ----------
    name: str
        見本の名前
    method: str
        選べない作り方 (rule か pretrained)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 見本の写しの作り方だけを書き換え
    problem = copy.deepcopy(example_problem(name))
    problem["ml"]["parts"][0]["method"] = method

    return problem


def test_methods_all_train() -> None:
    """
    作り方の選択肢が学習する作り方だけであることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 選択肢と名前の表
    values = [item["value"] for item in METHODS]
    assert values == ["head", "partial", "finetune", "scratch"]
    # 名前の表は古い答えのために選べない作り方の名前も持つ
    assert list(METHOD_NAMES) == ["rule", "pretrained", *values]
    assert METHOD_NAMES["pretrained"] == "既製のモデルをそのまま"
    item = next(entry for entry in questions(example_problem("総菜を作る量"))
                if entry["id"] == f"{PART}.method")
    assert [choice["value"] for choice in item["choices"]] == values
    assert "規則" not in item["help"]
    with pytest.raises(ValueError, match="選択肢から選んで"):
        answer(example_problem("総菜を作る量"), f"{PART}.method", "rule")


def test_ml_use_help() -> None:
    """
    「機械学習を使いますか」の説明が, 使わない答えと比べる相手への案内を
    持つことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 使わないは要らないと分かっているときの答え. 確かめたいなら使うと
    # 答えて比べる相手に入れる
    item = next(entry for entry in questions(example_problem("総菜を作る量"))
                if entry["id"] == "ml.use")
    assert "分かっているときの答え" in item["help"]
    assert "「使う」と答え" in item["help"]
    assert "比べる相手" in item["help"]


@pytest.mark.parametrize("method", sorted(RETIRED))
def test_retired_method_check(method: str) -> None:
    """
    選べない作り方の答えが残った問題は, 作り方の問いに選び直す案内を
    出し, 他の確認も続けることを確かめる関数

    Parameters
    ----------
    method: str
        選べない作り方

    Returns
    ----------
    None
    """
    # 作り方の問いに 1 件だけ, 知らない値の文ではなく選び直す案内
    for name in ("総菜を作る量", "解約の引き止め",
                 "図形の写真の仕分け (自前の学習)"):
        problem = old_problem(name, method)
        found = [item for item in check(problem)
                 if item["id"] == f"{PART}.method"]
        assert len(found) == 1, name
        assert found[0]["level"] == "error"
        message = found[0]["message"]
        assert "知らない値" not in message
        assert "選び直して" in message
        for words in RETIRED[method]:
            assert words in message, (name, words)

        # 形の確認で止めず, 作り方の他は見本と同じ確認
        others = [item for item in check(problem)
                  if item["id"] != f"{PART}.method"]
        assert others == [item for item in check(example_problem(name))
                          if item["id"] != f"{PART}.method"], name


@pytest.mark.parametrize("method", sorted(RETIRED))
def test_retired_method_reads(tmp_path: Path, method: str) -> None:
    """
    選べない作り方の答えが残ったファイルは, 読めるまま残し, 別の作り方に
    読み替えず, 書き出しと受け渡しは同じ案内で止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    method: str
        選べない作り方

    Returns
    ----------
    None
    """
    # 手で書いたファイルの読み込みと保存 (答えはそのまま)
    problem = old_problem("解約の引き止め", method)
    path = tmp_path / "problem.yaml"
    path.write_text(yaml.safe_dump(problem, allow_unicode=True),
                    encoding="utf-8")
    loaded = load_problem(path)
    assert loaded["ml"]["parts"][0]["method"] == method
    save_problem(loaded, tmp_path / "saved.yaml")
    assert load_problem(tmp_path / "saved.yaml")["ml"]["parts"][0][
        "method"
    ] == method

    # 問いの一覧と要約は出る. 型は役割から決まる (読み替えて書き出さない)
    item = next(entry for entry in questions(loaded)
                if entry["id"] == f"{PART}.method")
    assert item["value"] == method
    assert describe(loaded)
    assert skeleton_type(loaded) == "column"

    # 書き出しと受け渡しは, 確認と同じ案内で止める
    message = project_error(loaded)
    assert message is not None and "選び直して" in message
    with pytest.raises(ValueError) as raised:
        make_project(loaded, tmp_path / "project")
    assert str(raised.value) == message
    assert not (tmp_path / "project").exists()
    with pytest.raises(ValueError, match="選べなくなりました"):
        handoff(loaded)

    # 作り方を選び直せば渡せる
    fixed = answer(loaded, f"{PART}.method", "scratch")
    assert handoff(fixed)["part"]["method"] == "scratch"


def test_retired_method_in_chained() -> None:
    """
    段に分けた問題でも, 選べない作り方の答えが残った段の問いに案内を
    出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 段目に 1 段目と同じ答えを入れ, 作り方だけを規則に書き換え
    problem = add_part(example_problem("総菜を作る量"), "傘")
    for key, value in EXAMPLES["総菜を作る量"]:
        if key.startswith(f"{PART}."):
            moved = "ml.parts.1." + key[len(f"{PART}."):]
            problem = answer(problem, moved, value)
    problem["ml"]["parts"][1]["method"] = "rule"
    found = [item for item in check(problem)
             if item["id"] == "ml.parts.1.method"]
    assert len(found) == 1
    assert found[0]["message"].startswith("「傘」の段: 作り方の「規則」")
