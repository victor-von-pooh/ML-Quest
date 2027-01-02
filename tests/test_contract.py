from pathlib import Path
from typing import Optional

import pytest
import yaml

from ml_quest import (
    BASED_COLUMN_MODEL_EXAMPLES, COLUMN_MODEL_EXAMPLES, SKELETON_TYPES,
    answer, check_model_contract, column_model_applies, column_model_example,
    example_problem, make_project, model_contract, model_example, new_problem,
    skeleton_type, with_reduction
)
from ml_quest.contract import ASSEMBLY_CONTRACTS
from ml_quest.frames import (
    BUNDLE_FORMS, DEFAULT_DECODING, TEXT_DECODINGS, frame_of
)
from ml_quest.problem import set_value

# 役割の場所
PART = "ml.parts.0"

# 骨組みの型ごとの, 列の予測の見本から変える答え
ANSWERS = {
    "column": {},
    "items": {f"{PART}.target.kind": "mask"},
    "anomaly": {f"{PART}.target.kind": "anomaly",
                f"{PART}.anomaly.score": "autoencoder"},
    "demand": {f"{PART}.target.kind": "demand"},
    "generate": {f"{PART}.role": "generate", f"{PART}.target.kind": "image"},
    "table": {f"{PART}.role": "generate", f"{PART}.target.kind": "table"},
    "rank": {f"{PART}.role": "rank"},
    "group": {f"{PART}.role": "group"},
    "policy": {f"{PART}.role": "effect", f"{PART}.autonomous": True},
    "uplift": {f"{PART}.role": "effect", f"{PART}.collect": "log"},
    "price": {f"{PART}.role": "effect", f"{PART}.collect": "log",
              f"{PART}.varied": "price"},
    "assembly": {f"{PART}.target.kind": "text", f"{PART}.output": "text"},
    "compose": {f"{PART}.role": "compose"},
    "blocks": {},
}

# 入れたデータの読み込みの名前を書く型 (入力の種類で決まる型)
LOADERS = {"assembly": "audio_folder", "blocks": "audio_folder"}

# 何の問題かを 6 項目に書く型 (部品で組む型) の, 問題の名前の並び
WRITTEN = {"blocks": ["表現学習", "クラスタリング"]}

# 骨組みの型ごとの, 約束の入力と出力の名前 (None は約束無し)
NAMES = {
    "column": None,
    "items": None,
    "anomaly": (["x"], ["recon"]),
    "rank": (["user", "item"], ["score"]),
    "group": (["x"], ["embedding", "similarity"]),
    "uplift": (["x"], ["treated", "control"]),
    "price": (["x"], ["units"]),
    "demand": (["x"], ["quantiles"]),
    "table": ([None, None], [None]),
    "generate": ([None, None, "cond"], [None]),
    "policy": ([None], [None]),
    "assembly": ([None, "decoder_input_ids"], [None, "lengths"]),
    "compose": None,
    "blocks": None,
}

# 約束に合う定義 (骨組みの型ごと. 入力の最後の大きさは WIDTHS)
SPECS = {
    "anomaly": {"inputs": {"x": {"shape": [8, 5]}},
                "outputs": {"recon": "dec"}},
    "rank": {"inputs": {"user": {"shape": [8, 3]},
                        "item": {"shape": [8, 4]}},
             "outputs": {"score": "dot", "user_embedding": "u"}},
    "group": {"inputs": {"x": {"shape": [8, 5]}},
              "outputs": {"embedding": "e", "similarity": "s"}},
    "uplift": {"inputs": {"x": {"shape": [8, 5]}},
               "outputs": {"treated": "t", "control": "c"}},
    "price": {"inputs": {"x": {"shape": [8, 5]}},
              "outputs": {"units": "u"}},
    "demand": {"inputs": {"x": {"shape": [8, 5]}},
               "outputs": {"quantiles": "q"}},
    "table": {"inputs": {"row": {"shape": [8, 5], "dtype": "float32"},
                         "step": {"shape": [8], "dtype": "int64"}},
              "outputs": {"noise": "n"}},
    "generate": {"inputs": {"image": {"shape": [8, 3, 4, 4]},
                            "step": {"shape": [8], "dtype": "int64"}},
                 "outputs": {"noise": "n"}},
    "policy": {"inputs": {"obs": {"shape": [1, 5]}},
               "outputs": {"action": "head"}},
}

# 最後の大きさの鍵から数
WIDTHS = {"features": 5, "users": 3, "items": 4, "observations": 5}


def problem_of(kind: str, extra: Optional[dict] = None) -> dict:
    """
    テンプレートの型に合う問題の設定を作る関数

    Parameters
    ----------
    kind: str
        テンプレートの型 (ANSWERS の鍵)
    extra: Optional[dict] = None
        さらに書く答え

    Returns
    ----------
    problem: dict
        問題の設定 (列の予測の見本から答えを変えたもの)
    """
    # 見本への答えの書き込み
    problem = example_problem("総菜を作る量")
    if kind in WRITTEN:
        problem = with_reduction(problem, {
            "problems": [{"kind": name} for name in WRITTEN[kind]]
        })
    for key, value in {**ANSWERS[kind], **(extra or {})}.items():
        problem = answer(problem, key, value)
    if kind in LOADERS:
        set_value(problem, "data.loader", LOADERS[kind])

    return problem


def ids_of(found: list[dict]) -> list[str]:
    """
    確認の場所を並べる関数

    Parameters
    ----------
    found: list[dict]
        確認

    Returns
    ----------
    ids: list[str]
        場所 (確認の順)
    """
    # 全てエラーの重大度
    assert all(item["level"] == "error" for item in found)
    ids = [item["id"] for item in found]

    return ids


def test_model_contract_every_type() -> None:
    """
    テンプレートの型ごとの約束の入力と出力の名前を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 全ての型の確認
    assert set(ANSWERS) == set(SKELETON_TYPES) == set(NAMES)
    for kind, names in NAMES.items():
        problem = problem_of(kind)
        assert skeleton_type(problem) == kind
        contract = model_contract(problem)
        if names is None:
            assert contract is None, kind
            continue
        assert contract["skeleton"] == kind
        assert [item["name"] for item in contract["inputs"]] == names[0]
        assert [item["name"] for item in contract["outputs"]] == names[1]
        keys = {"name", "dtype", "width", "size", "label", "text", "offset",
                "optional"}
        # 型 assembly の出力は 1 件の形と入力にそろうかも持つ
        shaped = {"shape", "aligned"} if kind == "assembly" else set()
        for item in contract["inputs"]:
            assert set(item) == keys
        for item in contract["outputs"]:
            assert set(item) == keys | shaped
            assert (item["label"] is None) == (item["width"] is None)

    # 機械学習を使わない場合と, 距離に基づく度合い
    assert model_contract(new_problem("x")) is None
    distance = problem_of("anomaly", {f"{PART}.anomaly.score": "distance"})
    assert model_contract(distance) is None


def test_model_contract_widths() -> None:
    """
    約束の最後の大きさの鍵と, 問題の設定で決まる大きさを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 異常の検知は入力と出力が学習に使う列の数
    anomaly = model_contract(problem_of("anomaly"))
    assert anomaly["inputs"][0]["width"] == "features"
    assert anomaly["inputs"][0]["label"] == "学習に使う列の数"
    assert anomaly["outputs"][0]["width"] == "features"
    assert anomaly["extra_outputs"]

    # 並べるはユーザーと品物の数, まとめるは符号化した行の幅
    rank = model_contract(problem_of("rank"))
    assert [item["width"] for item in rank["inputs"]] == ["users", "items"]
    group = model_contract(problem_of("group"))
    assert group["inputs"][0]["label"] == "エンコード後の列数"

    # 効果の見積もりと値段は列の数の言葉と, 出力の大きさ 1
    uplift = model_contract(problem_of("uplift"))
    assert "処置の列を除いた" in uplift["inputs"][0]["label"]
    assert [item["size"] for item in uplift["outputs"]] == [1, 1]
    single = model_contract(problem_of(
        "uplift", {f"{PART}.uplift.learner": "s_learner"}
    ))
    assert single["skeleton"] == "uplift"
    assert [item["name"] for item in single["inputs"]] == ["x"]
    assert single["inputs"][0]["width"] == "features"
    assert single["inputs"][0]["offset"] == 1
    assert uplift["inputs"][0]["offset"] == 0
    assert "学習に使う列の数 + 1" in single["inputs"][0]["label"]
    assert [(item["name"], item["size"]) for item in single["outputs"]] == [
        ("outcome", 1)
    ]
    price = model_contract(problem_of("price"))
    assert price["inputs"][0]["label"] == "特徴の列と値段の列の数"
    assert price["outputs"][0]["size"] == 1

    # 需要の水準の数は 0.5 と答えた水準
    demand = model_contract(problem_of(
        "demand", {f"{PART}.demand.levels": [0.1, 0.9]}
    ))
    assert demand["outputs"][0]["width"] == "levels"
    assert demand["outputs"][0]["size"] == 3

    # 生成は時刻を型で見分け, 他の出力を持てない
    table = model_contract(problem_of("table"))
    assert [item["dtype"] for item in table["inputs"]] == [None, "int64"]
    assert table["inputs"][0]["width"] == "features"
    assert not table["extra_outputs"]
    policy = model_contract(problem_of("policy"))
    assert policy["inputs"][0]["width"] == "observations"
    assert policy["outputs"][0]["width"] == "actions"


def test_check_model_contract_matches() -> None:
    """
    約束に合う定義では確認が空になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 合う定義と最後の大きさ (数を渡さなくても空)
    for kind, spec in SPECS.items():
        problem = problem_of(kind)
        assert check_model_contract(problem, spec, WIDTHS) == [], kind
        assert check_model_contract(problem, spec) == [], kind

    # 約束の無い骨組みは確認無し
    assert check_model_contract(problem_of("column"), {}) == []
    assert check_model_contract(new_problem("x"), {}) == []


def test_check_model_contract_named() -> None:
    """
    名前を決めたテンプレートで, 名前と最後の大きさの食い違いを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 入力と出力の名前の違い
    problem = problem_of("anomaly")
    spec = {"inputs": {"features": {"shape": [8, 5]}},
            "outputs": {"out": "dec"}}
    found = check_model_contract(problem, spec, WIDTHS)
    assert ids_of(found) == ["inputs", "inputs.features", "outputs"]
    assert "x" in found[0]["message"]
    assert "recon" in found[2]["message"]

    # 最後の大きさの違い (渡した数と比べる)
    spec = {"inputs": {"x": {"shape": [8, 4]}}, "outputs": {"recon": "d"}}
    found = check_model_contract(problem, spec, WIDTHS)
    assert ids_of(found) == ["inputs.x"]
    assert found[0]["message"] == ("入力 x の最後の次元の大きさを学習に使う列の数 "
                                   "5 にしてください (今は 4)。")
    assert check_model_contract(problem, spec) == []

    # ランキングの片方の入力の無い定義と, 品物の数の違い
    rank = problem_of("rank")
    spec = {"inputs": {"user": {"shape": [8, 3]}}, "outputs": {"score": "s"}}
    assert ids_of(check_model_contract(rank, spec, WIDTHS)) == ["inputs"]
    spec = {"inputs": {"user": {"shape": [8, 3]}, "item": {"shape": [8, 9]}},
            "outputs": {"score": "s"}}
    found = check_model_contract(rank, spec, WIDTHS)
    assert ids_of(found) == ["inputs.item"]
    assert "学習用のアイテムの数 4" in found[0]["message"]

    # まとめると効果の見積もりの出力の片方が無い定義
    for kind, name in (("group", "similarity"), ("uplift", "control")):
        spec = {"inputs": {"x": {"shape": [8, 5]}},
                "outputs": {key: "o" for key in SPECS[kind]["outputs"]
                            if key != name}}
        found = check_model_contract(problem_of(kind), spec, WIDTHS)
        assert ids_of(found) == ["outputs"], kind
        assert name in found[0]["message"]

    # 値段と需要の列の数の違い
    for kind in ("price", "demand"):
        spec = {**SPECS[kind], "inputs": {"x": {"shape": [8, 7]}}}
        found = check_model_contract(problem_of(kind), spec, WIDTHS)
        assert ids_of(found) == ["inputs.x"], kind


def test_check_model_contract_free() -> None:
    """
    名前を問わないテンプレートで, 数と型と最後の大きさの食い違いを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 表の生成の時刻の無い定義と, 入力の数の違い
    table = problem_of("table")
    spec = {"inputs": {"row": {"shape": [8, 5]}, "t": {"shape": [8]}},
            "outputs": {"noise": "n"}}
    found = check_model_contract(table, spec, WIDTHS)
    assert ids_of(found) == ["inputs"]
    assert "int64" in found[0]["message"]
    spec = {"inputs": {"row": {"shape": [8, 5]}}, "outputs": {"noise": "n"}}
    assert ids_of(check_model_contract(table, spec, WIDTHS)) == ["inputs"]

    # 符号化した行の幅の違いと, 出力の数の違い
    spec = {"inputs": {"row": {"shape": [8, 6]},
                       "t": {"shape": [8], "dtype": "int64"}},
            "outputs": {"noise": "n", "extra": "e"}}
    found = check_model_contract(table, spec, WIDTHS)
    assert ids_of(found) == ["inputs.row", "outputs"]
    assert "エンコード後の列数 5" in found[0]["message"]

    # 方策の観測の要素の数の違い (渡さなければ見ない)
    policy = problem_of("policy")
    spec = {"inputs": {"obs": {"shape": [1, 3]}}, "outputs": {"a": "h"}}
    assert ids_of(check_model_contract(policy, spec, WIDTHS)) == [
        "inputs.obs"
    ]
    assert check_model_contract(policy, spec) == []

    # 崩れた定義は入力と出力の無い定義の扱い
    found = check_model_contract(table, {"inputs": [], "outputs": None})
    assert ids_of(found) == ["inputs", "outputs"]
    assert ids_of(check_model_contract(problem_of("price"), "x")) == [
        "inputs", "outputs"
    ]


def test_contract_examples() -> None:
    """
    モデルの作成のテンプレート (ML-ModelControl の同梱の例) が約束に合うことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # テンプレートの書き換える引数をそのまま最後の大きさに
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    for kind in ("anomaly", "rank", "group", "uplift", "price", "demand",
                 "table"):
        problem = problem_of(kind)
        name = model_example(problem)
        args = modelcontrol.example_args(name)
        spec = modelcontrol.adapt_example(name, args)
        assert check_model_contract(problem, spec, args) == [], kind

        # 入力の幅を変えると食い違い
        changed = {**args, "features": args.get("features", 0) + 1}
        if "features" in args:
            found = check_model_contract(problem, spec, changed)
            assert len(found) == 1, kind

    # S-learner のテンプレートの入力の幅は, 渡した学習に使う列の数 + 処置の列の
    # 1 で, 学習に使う列の数だけの幅の食い違い. T-learner のテンプレートの出力の
    # 食い違い
    single = problem_of("uplift", {f"{PART}.uplift.learner": "s_learner"})
    name = model_example(single)
    assert name == "tabular_uplift_s"
    spec = modelcontrol.adapt_example(name, {"features": 3})
    assert check_model_contract(single, spec, {"features": 2}) == []
    narrow = modelcontrol.adapt_example(name, {"features": 2})
    found = check_model_contract(single, narrow, {"features": 2})
    assert [item["id"] for item in found] == ["inputs.x"]
    assert "学習に使う列の数 + 1) 3" in found[0]["message"]
    other = modelcontrol.adapt_example("tabular_uplift", {"features": 3})
    assert ids_of(check_model_contract(single, other)) == ["outputs"]


def test_model_example_methods() -> None:
    """
    列の予測でない型のテンプレートを, 一から学習のときだけ勧めることを確かめる
    関数

    学習済みの重みを元に学ぶ作り方 (頭だけ, 一部, 全体) は列の予測でない型
    ではテンプレートを書き出せず, 同梱の例も学習済みの重みを読む部品を持たない.
    古い問題の設定に残った選べない作り方 (規則と学習済みのモデルをそのまま)
    にも勧めない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 一から学習なら型ごとの同梱の例, 他の作り方は無し
    for kind in ("anomaly", "rank", "group", "uplift", "price", "demand",
                 "table", "items"):
        problem = problem_of(kind)
        assert model_example(problem) is not None, kind
        for method in ("head", "partial", "finetune"):
            based = answer(problem, f"{PART}.method", method)
            assert model_example(based) is None, (kind, method)
        for method in ("rule", "pretrained"):
            old = problem_of(kind)
            old["ml"]["parts"][0]["method"] = method
            assert model_example(old) is None, (kind, method)


def test_column_model_example() -> None:
    """
    列の予測のテンプレートが, 問題の設定の判定 (作り方を含む) と入力の種類で
    決まり, 名前が ML-ModelControl の同梱の例にあることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 一から学習する列の予測の分類 (見本の解約の引き止め)
    churn = example_problem("解約の引き止め")
    assert column_model_example(churn, "table") == "mlp"
    # 入力の種類で引く (画像の入力の分類は cnn_classifier). 求められなければ None
    assert column_model_example(churn, "image") == "cnn_classifier"
    assert column_model_example(churn, None) is None
    # 文の入力の分類は lstm_classifier, 点群の入力の分類は
    # point_cloud_classifier
    assert column_model_example(churn, "text") == "lstm_classifier"
    assert column_model_example(
        churn, "pointcloud"
    ) == "point_cloud_classifier"
    shapes = example_problem("図形の写真の仕分け (自前の学習)")
    assert column_model_example(shapes, "image") == "cnn_classifier"
    # 列の予測でない役割と, 古い問題の設定に残った選べない作り方 (規則と
    # 学習済みのモデルをそのまま) は None
    group = answer(example_problem("解約の引き止め"), f"{PART}.role",
                   "group")
    coupon = example_problem("クーポンを配る相手 (効果の見積もり)")
    retired = []
    for method in ("rule", "pretrained"):
        old = example_problem("図形の写真の仕分け (自前の学習)")
        old["ml"]["parts"][0]["method"] = method
        retired.append(old)
    for problem in (group, coupon, *retired):
        assert column_model_example(problem, "table") is None
        assert column_model_example(problem, "image") is None
        assert column_model_applies(problem) is False
    # 当たるかだけを返す関数は入力の種類を問わず同じ判定
    assert column_model_applies(churn) is True
    assert column_model_applies(shapes) is True
    # 学習済みの重みを元に学ぶ作り方は, 学習済みの重みを読む部品を持つテンプレートの表で
    # 引く (画像の分類と回帰, 文の分類だけ. 表は無し)
    for method in ("head", "partial", "finetune"):
        based = example_problem("図形の写真の仕分け (自前の学習)")
        based["ml"]["parts"][0]["method"] = method
        assert column_model_applies(based) is True
        assert column_model_example(
            based, "image"
        ) == "pretrained_image_classifier"
        assert column_model_example(based, "text") == "bert_classifier"
        assert column_model_example(
            based, "audio"
        ) == "pretrained_audio_classifier"
        assert column_model_example(based, "table") is None
    based_forecast = example_problem("総菜を作る量")
    based_forecast["ml"]["parts"][0]["method"] = "head"
    assert column_model_applies(based_forecast) is False
    assert column_model_example(based_forecast, "table") is None
    # 時系列の予測は過去の値の列を並べた表なので全結合のテンプレート
    forecast = example_problem("総菜を作る量")
    assert column_model_applies(forecast) is True
    assert column_model_example(forecast, "table") == "mlp"
    assert column_model_example(forecast, "image") is None
    assert column_model_example(forecast, "text") is None
    # 対応表のキー
    assert set(COLUMN_MODEL_EXAMPLES) == {
        ("image", "classification"), ("text", "classification"),
        ("pointcloud", "classification"), ("table", "classification"),
        ("table", "regression"),
        ("table", "forecasting"),
    }

    assert set(BASED_COLUMN_MODEL_EXAMPLES) == {
        ("image", "classification"), ("image", "regression"),
        ("text", "classification"), ("audio", "classification")
    }

    # 名前は ML-ModelControl の同梱の例 (入れていなければ飛ばす)
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    names = {item["name"] for item in modelcontrol.list_examples()}
    assert set(COLUMN_MODEL_EXAMPLES.values()) <= names
    assert set(BASED_COLUMN_MODEL_EXAMPLES.values()) <= names


def test_model_contract_frame() -> None:
    """
    約束のある型ごとに, 枠の名前, 推論パッケージの出力の形, 1 件の出力の
    大きさが約束に入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 枠と出力の形は表の値で, 約束のある型は出力の形が 1 つ
    for kind in SKELETON_TYPES:
        contract = model_contract(problem_of(kind))
        if contract is None:
            continue
        if kind == "assembly":
            # 部品の組は出力の部品の約束から (枠は部品の枠. 手順は既定の
            # 戻し方のもの)
            part = ASSEMBLY_CONTRACTS["text"]
            assert (contract["frame"], contract["form"],
                    contract["per_item"], contract["procedure"]) == (
                "generate", part["form"], part["per_item"],
                TEXT_DECODINGS[DEFAULT_DECODING]["procedure"]
            )
            continue
        forms, per_item = BUNDLE_FORMS[kind]
        assert contract["frame"] == frame_of(kind), kind
        assert contract["form"] == forms[0], kind
        assert len(forms) == 1, kind
        assert contract["per_item"] == per_item, kind
    assert model_contract(problem_of("policy"))["frame"] == "act"
    assert model_contract(problem_of("price"))["form"] == "effect"


def test_methods_keep_project(tmp_path: Path) -> None:
    """
    同じ問題で作り方を変えて書き出しても, 監視する指標, 比べる相手,
    推論パッケージの作り方が揃うことを確かめる関数

    学習済みの重みを元に学ぶ作り方は, 一から学習の学習のスクリプトに作り方の
    行を足すだけで, 一から学習の行 (指標, 比べる相手, 推論パッケージ) は
    全て残る. config は学習率と学習するパラメータの名前だけが違う

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 作り方ごとに書き出す
    scripts = {}
    configs = {}
    for method in ("scratch", "head", "partial", "finetune"):
        problem = answer(example_problem("総菜を作る量"), f"{PART}.method",
                         method)
        place = tmp_path / method
        make_project(problem, place)
        scripts[method] = (place / "train.py").read_text(encoding="utf-8")
        configs[method] = yaml.safe_load(
            (place / "configs/default/train.yaml").read_text(
                encoding="utf-8"
            )
        )

    # 一から学習の行は, 読み込む関数の行を除いて全て残る
    base = {line for line in scripts["scratch"].splitlines()
            if not line.startswith("from ml_modelcontrol import")}
    for method, script in scripts.items():
        assert base <= set(script.splitlines()), method
        assert "make_bundle(" in script, method
        for key in ("monitor", "mode"):
            assert configs[method]["trainer"][key] == (
                configs["scratch"]["trainer"][key]
            ), method
