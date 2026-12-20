import copy
from pathlib import Path

import pytest
import yaml

from ml_quest import (
    METHOD_NAMES, METHODS, add_part, answer, check, describe,
    example_problem, handoff, load_problem, make_project, new_problem,
    RETIRED_METHODS, project_error, project_finding, questions,
    save_problem, skeleton_type
)
from ml_quest.examples import EXAMPLES
from ml_quest.problem import set_value

# 役割の場所
PART = "ml.parts.0"

# 選べない作り方 (学習しない作り方) と, 案内の文に入る言葉
RETIRED = {
    "rule": ("「規則」", "「使わない」", "機械学習を使わない比べる相手"),
    "pretrained": ("「既製のモデルをそのまま」", "重みを元に学ぶ作り方",
                   "重みは使いません"),
}

# 既製のモデルをそのまま使う作り方で作られた古い問題の設定の答え (作り方
# を外す前の問題の例と同じ答え. 学習しない作り方では問わなかった問いは
# 空のまま)
OLD_ANSWERS = {
    "写真の仕分け (既製のモデル)": [
        ("issue.owner", "写真の整理の担当"),
        ("issue.pain", "届く写真に何が写っているかを人が見て仕分けていて、"
                       "1 日に何時間もかかる"),
        ("issue.current", "担当が 1 枚ずつ見て、写っているものの名前を付ける"),
        ("issue.kpi.name", "仕分けにかかる時間"),
        ("issue.kpi.unit", "時間 / 日"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 3),
        ("issue.kpi.target", 1),
        ("decomposition", [
            {"cause": "写っているものの名前を人が 1 枚ずつ付ける",
             "lever": "既製のモデルで名前の候補を付け、人は確かめるだけに"
                      "する", "ml": True},
            {"cause": "仕分け先の決まりが人ごとに違う",
             "lever": "種類ごとの仕分け先の表を作る", "ml": False},
        ]),
        ("action.what", "写真の仕分け先"),
        ("action.who", "写真の整理の担当"),
        ("action.when", "写真が届いたとき"),
        ("ml.use", True),
        ("ml.reason", "写っているものは多くの種類があり、決まりでは分けられ"
                      "ない。ImageNet の種類で足りるので学習しない"),
        (f"{PART}.role", "predict"),
        (f"{PART}.unit", "row"),
        (f"{PART}.output", "class"),
        (f"{PART}.target.source", "none"),
        (f"{PART}.method", "pretrained"),
        (f"{PART}.target.kind", "column"),
        (f"{PART}.ready.library", "torchvision"),
        (f"{PART}.ready.model", "resnet18"),
        (f"{PART}.ready.weights", "IMAGENET1K_V1"),
        (f"{PART}.ready.sha256", "8ec1484cdbb88ded96d21c3a5936faf3cdcc665aef"
                                 "92f331f675d0c63038f0ba"),
        (f"{PART}.what", "写真に写っているものの種類 (ImageNet の 1000 種類)"),
        (f"{PART}.item", "写真 1 枚"),
        (f"{PART}.baseline", "担当が 1 枚ずつ見て名前を付ける"),
        (f"{PART}.consumer", "human"),
        ("verification.method", "trial"),
        ("verification.trial", "1 週間、候補を見ながら仕分ける"),
        ("verification.success", "仕分けにかかる時間が 1 日 1 時間になる"),
        ("operation.review", "月に 1 回"),
        ("operation.stop", "候補の直しが半分を超えたら止める"),
    ],
    "商品の写真のグループ分け (既製の埋め込み)": [
        ("issue.owner", "通販の売り場の担当"),
        ("issue.pain", "商品の写真が増え、似た見た目の商品をまとめた売り場の"
                       "棚を作るのに時間がかかる"),
        ("issue.current", "担当が写真を見比べて、似た商品を手で棚に分ける"),
        ("issue.kpi.name", "棚を作るのにかかる時間"),
        ("issue.kpi.unit", "時間 / 月"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 20),
        ("issue.kpi.target", 5),
        ("decomposition", [
            {"cause": "似た見た目の商品を人が全て見比べる",
             "lever": "既製のモデルの埋め込みで写真をグループに分け、人はグループを"
                      "見て名前を付けるだけにする", "ml": True},
            {"cause": "棚の名前の付け方が決まっていない",
             "lever": "棚の名前の決まりを作る", "ml": False},
        ]),
        ("action.what", "商品を並べる売り場の棚"),
        ("action.who", "通販の売り場の担当"),
        ("action.when", "新しい商品の写真が届いたとき"),
        ("ml.use", True),
        ("ml.reason", "見た目の似方は決まりで書けない。正解のグループは無いが、"
                      "画像の分類の既製のモデルの埋め込みで似た写真が近く"
                      "なるので学習しない"),
        (f"{PART}.role", "group"),
        (f"{PART}.unit", "row"),
        (f"{PART}.output", "cluster"),
        (f"{PART}.target.source", "none"),
        (f"{PART}.method", "pretrained"),
        (f"{PART}.ready.library", "torchvision"),
        (f"{PART}.ready.model", "resnet18"),
        (f"{PART}.ready.weights", "IMAGENET1K_V1"),
        (f"{PART}.ready.sha256", "8ec1484cdbb88ded96d21c3a5936faf3cdcc665aef"
                                 "92f331f675d0c63038f0ba"),
        (f"{PART}.group.k", 4),
        (f"{PART}.group.stability", "seed"),
        (f"{PART}.what", "見た目の似た商品のグループ"),
        (f"{PART}.item", "商品の写真 1 枚"),
        (f"{PART}.baseline", "担当が写真を見比べて手で分ける"),
        (f"{PART}.consumer", "human"),
        ("verification.method", "trial"),
        ("verification.trial", "1 か月、グループを見ながら棚を作る"),
        ("verification.success", "棚を作るのにかかる時間が月 5 時間になる"),
        ("operation.review", "月に 1 回"),
        ("operation.stop", "グループを見ても棚に使えないと担当が判断したら止める"),
    ],
    "似た商品の写真を探す (既製の埋め込み)": [
        ("issue.owner", "通販の売り場の担当"),
        ("issue.pain", "客から届いた商品の写真に似た商品を探すのに時間が"
                       "かかり、見つからずに問い合わせが残る"),
        ("issue.current", "担当が商品の一覧を見比べて、似た商品を探す"),
        ("issue.kpi.name", "似た商品を返すまでの時間"),
        ("issue.kpi.unit", "分 / 件"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 15),
        ("issue.kpi.target", 3),
        ("decomposition", [
            {"cause": "似た見た目の商品を人が一覧から全て見比べる",
             "lever": "既製のモデルの埋め込みで、写真に見た目の近い商品の"
                      "写真を上位から返し、人は候補から選ぶだけにする",
             "ml": True},
            {"cause": "商品の写真の撮り方がそろっていない",
             "lever": "撮り方の決まりを作る", "ml": False},
        ]),
        ("action.what", "客に返す似た商品の候補"),
        ("action.who", "通販の売り場の担当"),
        ("action.when", "客から商品の写真が届いたとき"),
        ("ml.use", True),
        ("ml.reason", "見た目の似方は決まりで書けない。画像の分類の既製の"
                      "モデルの埋め込みで似た写真が近くなるので学習しない"),
        (f"{PART}.role", "rank"),
        (f"{PART}.unit", "query"),
        (f"{PART}.output", "ranking"),
        (f"{PART}.target.source", "none"),
        (f"{PART}.method", "pretrained"),
        (f"{PART}.ready.library", "torchvision"),
        (f"{PART}.ready.model", "resnet18"),
        (f"{PART}.ready.weights", "IMAGENET1K_V1"),
        (f"{PART}.ready.sha256", "8ec1484cdbb88ded96d21c3a5936faf3cdcc665aef"
                                 "92f331f675d0c63038f0ba"),
        (f"{PART}.what", "クエリの写真に見た目の近い商品の写真"),
        (f"{PART}.item", "クエリの写真 1 枚"),
        (f"{PART}.baseline", "担当が商品の一覧を見比べて探す"),
        (f"{PART}.consumer", "human"),
        ("action.decision", {"type": "search", "k": 5,
                             "max_latency_ms": 200}),
        ("verification.method", "trial"),
        ("verification.trial", "1 か月、候補を見ながら似た商品を返す"),
        ("verification.success", "似た商品を返すまでの時間が 1 件 3 分に"
                                 "なる"),
        ("operation.review", "月に 1 回"),
        ("operation.stop", "候補に似た商品が無いと担当が判断した件が半分を"
                           "超えたら止める"),
    ],
}

# 古い答えのうち, 今の answer が断る値 (直に書く)
OLD_ONLY = (f"{PART}.method", f"{PART}.ready.", "action.decision")

# 古い問題ごとに, 選び直すときに案内する作り方
OLD_CHOICES = {
    "写真の仕分け (既製のモデル)": "head",
    "商品の写真のグループ分け (既製の埋め込み)": "scratch",
    "似た商品の写真を探す (既製の埋め込み)": "scratch",
}


def made_old_problem(name: str) -> dict:
    """
    既製のモデルをそのまま使う作り方で作られた古い問題の設定を作る関数

    今の answer が断る値は, 手で書いたファイルと同じく直に書く

    Parameters
    ----------
    name: str
        古い問題の名前 (OLD_ANSWERS のキー)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 今も選べる答えは answer で, 断られる答えは後から直に
    problem = new_problem(name)
    kept = []
    for key, value in OLD_ANSWERS[name]:
        if key.startswith(OLD_ONLY):
            kept.append((key, value))
        else:
            problem = answer(problem, key, value)
    for key, value in kept:
        set_value(problem, key, value)

    return problem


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
    assert RETIRED_METHODS == ("rule", "pretrained")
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


@pytest.mark.parametrize("name", sorted(OLD_ANSWERS))
def test_made_old_problem(tmp_path: Path, name: str) -> None:
    """
    既製のモデルをそのまま使う作り方で作られた古い問題は, 他の問いが空
    でも, 確認, 書き出し, 受け渡しの文の先頭に選び直す案内を出すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        古い問題の名前

    Returns
    ----------
    None
    """
    # 読み込みと保存で古い答えはそのまま
    problem = made_old_problem(name)
    path = tmp_path / "problem.yaml"
    save_problem(problem, path)
    loaded = load_problem(path)
    part = loaded["ml"]["parts"][0]
    assert part["method"] == "pretrained"
    assert part["ready"]["model"] == "resnet18"

    # 学習しない作り方では問わなかった問いが空のまま残る
    found = check(loaded)
    assert any("答えてください" in item["message"] for item in found)

    # 確認の先頭が選び直す案内
    head = "作り方の「既製のモデルをそのまま」は選べなくなりました。"
    assert found[0]["id"] == f"{PART}.method"
    assert found[0]["message"].startswith(head)
    choice = METHOD_NAMES[OLD_CHOICES[name]]
    assert f"「{choice}」" in found[0]["message"]
    # 選び直すよう頼む文は 1 回だけ
    assert found[0]["message"].count("作り方を選び直してください") == 1

    # 書き出しと受け渡しの文の先頭も同じ案内
    start = f"問題に直すところがあります: {head}"
    message = project_error(loaded)
    assert message is not None and message.startswith(start)
    with pytest.raises(ValueError) as raised:
        make_project(loaded, tmp_path / "project")
    assert str(raised.value) == message
    with pytest.raises(ValueError) as raised:
        handoff(loaded)
    assert str(raised.value).startswith(start)

    # 案内のとおりに選び直すと, 作り方では断られない
    fixed = answer(loaded, f"{PART}.method", OLD_CHOICES[name])
    assert all(item["id"] != f"{PART}.method" for item in check(fixed))
    finding = project_finding(fixed)
    assert finding is None or finding["id"] != f"{PART}.method"
    assert "選べなくなりました" not in str(project_error(fixed))
