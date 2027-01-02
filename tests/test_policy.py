import copy
from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    FEATURES, FORMAT_VERSION, add_part, answer, check, describe,
    example_problem, handoff, is_ready, load_problem, model_answer_version,
    new_problem, questions, required_features, save_problem, stage_needs
)
from ml_quest.check import GUARD_NAMES, guard_numbers

# 役割の場所
PART = "ml.parts.0"

# 方策の守りの答え (行動の範囲と止める条件は名前と数の並び)
LIMITS = ("# 各関節の速さは毎秒 0.5 rad まで\n行動の下限: -0.5, -0.5\n"
          "行動の上限: 0.5, 0.5")
STOP = ("# 腕の先が台の上 0 から 0.3 m を出たら\n観測の下限: , 0\n"
        "観測の上限: , 0.3")
GUARDS = [("policy.action_limits", LIMITS), ("policy.stop", STOP),
          ("policy.fallback", "handover"),
          ("policy.approver", "設備の責任者")]


def effect_problem() -> dict:
    """
    見本の課題から, 効果の見積もりの役割の問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        問題の設定 (方策かどうかは答えていない)
    """
    # 1 から 4 と 9, 10 は見本のまま, 役割は作り直し
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    for key, value in [("role", "effect"), ("unit", "row"),
                       ("output", "effect"),
                       ("target.source", "intervention"),
                       ("method", "scratch"), ("what", "試しの出力"),
                       ("baseline", "今のやり方"),
                       ("evaluation.metric", "qini")]:
        problem = answer(problem, f"{PART}.{key}", value)

    return problem


def policy_problem() -> dict:
    """
    方策と答え, 守りを全て答えた問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        問題の設定 (シミュレータで集める)
    """
    # 方策, 集め方, 守り. 指標は方策の既定 (Qini 係数は方策に合わない)
    problem = effect_problem()
    for key, value in [("autonomous", True), ("collect", "simulator"),
                       ("simulator", "mujoco"), *GUARDS,
                       ("evaluation.metric", "reward")]:
        problem = answer(problem, f"{PART}.{key}", value)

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
    ids: list[str]
        error の項目の場所
    """
    # error だけ
    ids = [item["id"] for item in check(problem) if item["level"] == "error"]

    return ids


def test_effect_without_new_answers() -> None:
    """
    方策と集め方に答えていない効果の見積もりのファイルが, エラー無く
    渡せることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 方策と集め方の問いは任意なのでエラーにならず, 受け渡しは空と None
    problem = effect_problem()
    assert is_ready(problem)
    stages = handoff(problem)
    assert stages["requires"] == [] and stages["policy"] is None

    # 列の予測の見本も, 要る機能は空で方策の守りは None
    sample = handoff(example_problem("総菜を作る量"))
    assert sample["requires"] == [] and sample["policy"] is None
    assert set(sample) == {"part", "form", "data", "model", "training",
                           "inference", "requires", "needs", "policy",
                           "rank", "group", "anomaly", "uplift", "price",
                           "demand", "assembly", "blocks", "project"}


def test_policy_guards_handoff() -> None:
    """
    方策と答えると守りの問いが要り, 答えると受け渡しの policy になる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 方策と答えただけでは, 守りと承認の答えが足りない
    problem = answer(effect_problem(), f"{PART}.autonomous", True)
    missing = {f"{PART}.{key}" for key, _ in GUARDS}
    assert missing <= set(errors_of(problem))
    with pytest.raises(ValueError):
        handoff(problem)

    # 全て答えると渡せる (信号の名前と決めた行動は任意)
    problem = policy_problem()
    assert is_ready(problem)
    stages = handoff(problem)
    assert stages["policy"] == {
        "action_limits": LIMITS, "stop": STOP,
        "fallback": "handover", "fallback_action": None,
        "safety_key": "cost", "approver": "設備の責任者", "env_id": None,
    }
    assert stages["requires"] == ["rl", "mujoco"]
    assert stages["part"]["role"] == "effect"

    # 決めた行動は action のときだけ渡す
    problem = answer(problem, f"{PART}.policy.fallback_action", "止める")
    problem = answer(problem, f"{PART}.policy.safety_key", "unsafe")
    assert handoff(problem)["policy"]["fallback_action"] is None
    problem = answer(problem, f"{PART}.policy.fallback", "action")
    policy = handoff(problem)["policy"]
    assert policy["fallback_action"] == "止める"
    assert policy["safety_key"] == "unsafe"

    # 手で書いた番号の行動は数のまま渡す
    numbered = copy.deepcopy(problem)
    numbered["ml"]["parts"][0]["policy"]["fallback_action"] = 2
    assert is_ready(numbered)
    assert handoff(numbered)["policy"]["fallback_action"] == 2
    numbered["ml"]["parts"][0]["policy"]["fallback_action"] = [0.0, 0.5]
    assert is_ready(numbered)

    # 方策でないと答え直すと守りは渡さない (答えはファイルに残る). 指標は
    # 方策でない効果の見積もりの Qini 係数に選び直す
    problem = answer(problem, f"{PART}.autonomous", False)
    problem = answer(problem, f"{PART}.evaluation.metric", "qini")
    assert is_ready(problem)
    assert handoff(problem)["policy"] is None
    assert problem["ml"]["parts"][0]["policy"]["fallback"] == "action"


def test_policy_guard_numbers() -> None:
    """
    行動の範囲と止める条件の答えを数の並びとして読み, 読めない答えを
    確認の error にすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 説明の行を除き, ; の区切り, 全角の区切り, 括弧, 空と null, make_guards
    # の引数の名前を読む
    limits = GUARD_NAMES[f"{PART}.policy.action_limits"]
    stop = GUARD_NAMES[f"{PART}.policy.stop"]
    assert guard_numbers(LIMITS, limits) == (
        {"action_low": [-0.5, -0.5], "action_high": [0.5, 0.5]}, None
    )
    assert guard_numbers("選んでよい行動の番号: [0, 2]", limits) == (
        {"allowed_actions": [0, 2]}, None
    )
    assert guard_numbers("action_low: -1, null\naction_high: 1, 2",
                         limits) == (
        {"action_low": [-1, None], "action_high": [1, 2]}, None
    )
    assert guard_numbers("observation_low：null，-1; observation_high: 2, 3",
                         stop) == (
        {"observation_low": [None, -1], "observation_high": [2, 3]}, None
    )

    # 読めない答え (理由の文を返す)
    cases = [
        ("各関節の速さは毎秒 0.5 rad まで", limits, "「名前: 値」の形"),
        ("観測の下限: 0", limits,
         "名前「観測の下限」はこの問いでは書けません (書けるのは「行動の下限」"
         "「行動の上限」「選んでよい行動の番号」)"),
        ("行動の下限: 1\naction_low: 2", limits, "「行動の下限」が 2 回"),
        ("行動の下限: 1, 速い", limits, "行動の下限の値 速い は数ではありません"),
        ("行動の下限: inf", limits, "有限の数ではありません"),
        ("選んでよい行動の番号: 0.5", limits, "0 以上の整数ではありません"),
        ("選んでよい行動の番号: 0,", limits, "(空) は数ではありません"),
        ("行動の下限: , \n# 説明", limits, "数が 1 つもありません"),
        ("選んでよい行動の番号: 0\n行動の上限: 1", limits, "一緒に書けません"),
        ("観測の下限: 0, 0\n観測の上限: 1", stop,
         "「観測の下限」と「観測の上限」の要素の数が違います"),
        ("観測の下限: 2\n観測の上限: 1", stop, "より大きい"),
    ]
    for text, names, words in cases:
        numbers, reason = guard_numbers(text, names)
        assert numbers == {} and words in reason, (text, reason)

    # 文だけの答えは確認の error で, 書き出す前に止まる
    problem = answer(policy_problem(), f"{PART}.policy.action_limits",
                     "左右に押すだけ")
    problem = answer(problem, f"{PART}.policy.stop", "観測の下限: 1\n"
                     "観測の上限: 0")
    found = {item["id"]: item["message"] for item in check(problem)
             if item["level"] == "error"}
    assert "「左右に押すだけ」は「名前: 値」の形ではありません. 行動の範囲は数" \
        in found[f"{PART}.policy.action_limits"]
    assert "止める条件は数で書いてください" in found[f"{PART}.policy.stop"]
    for message in found.values():
        assert "action_" not in message and "observation_" not in message
        assert "null" not in message
    assert not is_ready(problem)
    with pytest.raises(ValueError):
        handoff(problem)

    # 方策でなくなった古い答えは見ない
    problem = answer(problem, f"{PART}.autonomous", False)
    assert f"{PART}.policy.action_limits" not in errors_of(problem)


@pytest.mark.parametrize("limits, words", [
    ("行動の下限: 0", "「行動の上限」がありません。分かれば書いて"),
    ("行動の上限: 5, 5",
     "要素 0, 1 の「行動の下限」がありません (要素の番号は 0 から)。"),
    ("行動の下限: , 0, 0\n行動の上限: 1, 1,",
     "要素 0 の「行動の下限」と、要素 2 の「行動の上限」がありません"),
    ("行動の下限: 0, 0\n行動の上限: 1, 1", None),
    ("選んでよい行動の番号: 0, 1", None)
])
def test_open_action_is_told_before_training(
    limits: str, words: Optional[str]
) -> None:
    """
    連続の行動に下限か上限の無い要素があれば, 書き出しを止めずに, 分かれば書く
    ように伝えることを確かめる関数

    Parameters
    ----------
    limits: str
        行動の範囲の答え
    words: Optional[str]
        注意に入る文 (注意が出ないなら None)

    Returns
    ----------
    None
    """
    key = f"{PART}.policy.action_limits"
    problem = answer(policy_problem(), key, limits)

    # 登録名のある環境は範囲を持ち, 記録から学ぶ課題は行動を試さない
    cases = [(problem, words is not None),
             (answer(problem, f"{PART}.env_id", "Pendulum-v1"), False),
             (answer(problem, f"{PART}.collect", "log"), False)]
    for item, told in cases:
        found = [note for note in check(item) if note["id"] == key]
        assert [note["level"] for note in found] == ["warning"] * told
        if told:
            assert words in found[0]["message"]
            assert "このままで構いません" in found[0]["message"]
    assert is_ready(problem) == is_ready(policy_problem())


@pytest.mark.parametrize("name, needed", [
    ("a.wav", []), ("a.WAV", []), ("a.m4a", ["audio"]), ("a.MP3", ["audio"])
])
def test_packed_sounds_need_reader(
    name: str, needed: list[str], tmp_path: Path
) -> None:
    """
    WAVE でない音声がリンクの先のフォルダにでもあれば, 音声を読む機能が要り, 上のフォ
    ルダを指すリンクがあっても止まらないことを確かめる関数

    Parameters
    ----------
    name: str
        音声のファイルの名前
    needed: list[str]
        要る機能の名前
    tmp_path: Path
        音声を置くフォルダ

    Returns
    ----------
    None
    """
    store, sounds = tmp_path / "store", tmp_path / "sounds"
    for folder in (store, sounds):
        folder.mkdir()
    (store / name).touch()
    (sounds / "b.wav").touch()
    (sounds / "linked").symlink_to(store)
    (sounds / "again").symlink_to(sounds)
    problem = answer(new_problem("試し"), "ml.use", True)
    problem["data"] = {"source": str(sounds), "loader": "audio_folder"}
    assert required_features(problem) == needed
    problem["data"]["loader"] = "image_folder"
    assert required_features(problem) == []

    # 画像と組にした音声
    problem["data"]["shapes"] = {"sound": {"kind": "audio", "shape": [1, 80]}}
    assert required_features(problem) == needed


def test_added_sound_is_found(tmp_path: Path) -> None:
    """
    下の階層のフォルダに後から足した WAVE でない音声も, 見落とさないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        音声を置くフォルダ

    Returns
    ----------
    None
    """
    (tmp_path / "low").mkdir()
    (tmp_path / "low" / "a.wav").touch()
    problem = answer(new_problem("試し"), "ml.use", True)
    problem["data"] = {"source": str(tmp_path), "loader": "audio_folder"}
    assert required_features(problem) == []
    (tmp_path / "low" / "b.m4a").touch()
    assert required_features(problem) == ["audio"]


def test_required_features() -> None:
    """
    必要な機能が答えから決まり, 要らなくなった問いの古い答えを使わない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 答えの途中 (新しい問題の設定) でも呼べる
    assert required_features(new_problem("試し")) == []

    # 記録からは要らず, 実際に試すなら rl
    problem = effect_problem()
    problem = answer(problem, f"{PART}.collect", "log")
    assert required_features(problem) == []
    problem = answer(problem, f"{PART}.collect", "online")
    assert required_features(problem) == ["rl"]

    # シミュレータは選ぶまで足りない答え. その他なら rl だけ
    problem = answer(problem, f"{PART}.collect", "simulator")
    assert f"{PART}.simulator" in errors_of(problem)
    problem = answer(problem, f"{PART}.simulator", "other")
    assert required_features(problem) == ["rl"]

    # ROS2 は方策のときだけ, GPU は全ての役割で
    problem = answer(problem, f"{PART}.ros2", True)
    assert required_features(problem) == ["rl"]
    problem = answer(problem, f"{PART}.autonomous", True)
    problem = answer(problem, f"{PART}.evaluation.metric", "reward")
    problem = answer(problem, "ml.gpu", True)
    assert required_features(problem) == ["rl", "ros2", "cuda"]

    # 確認にエラーがあっても返す (守りの答えが足りない)
    assert errors_of(problem)
    for key, value in GUARDS:
        problem = answer(problem, f"{PART}.{key}", value)
    assert handoff(problem)["requires"] == ["rl", "ros2", "cuda"]

    # 記録に戻すと, シミュレータの古い答えは使わない
    simulated = answer(problem, f"{PART}.simulator", "mujoco")
    assert required_features(simulated) == ["rl", "mujoco", "ros2", "cuda"]
    simulated = answer(simulated, f"{PART}.collect", "log")
    assert required_features(simulated) == ["ros2", "cuda"]

    # 役割を変えると, 効果の見積もりの答えは使わない
    problem = answer(problem, f"{PART}.role", "group")
    assert required_features(problem) == ["cuda"]

    # 機械学習を使わないなら何も要らない
    assert required_features(answer(problem, "ml.use", False)) == []

    # バージョン 1 の問題の設定も読める
    old = {"format_version": 1, "ml": {"use": True}}
    assert required_features(old) == []
    old["ml"]["gpu"] = True
    assert required_features(old) == ["cuda"]


def test_policy_questions() -> None:
    """
    方策の問いが効果の見積もりの役割だけで要り, 選択肢を持つこと
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 列の予測では要らない
    items = {item["id"]: item
             for item in questions(example_problem("総菜を作る量"))}
    assert not items[f"{PART}.autonomous"]["applies"]
    assert not items[f"{PART}.collect"]["applies"]
    assert items["ml.gpu"]["applies"]

    # 効果の見積もりで方策なら守りの問いが要る
    items = {item["id"]: item for item in questions(policy_problem())}
    for key in ("autonomous", "collect", "simulator", "ros2",
                "policy.action_limits", "policy.stop", "policy.fallback",
                "policy.safety_key", "policy.approver"):
        assert items[f"{PART}.{key}"]["applies"], key
    assert not items[f"{PART}.policy.fallback_action"]["applies"]
    assert [choice["value"] for choice in
            items[f"{PART}.policy.fallback"]["choices"]] == [
        "stop", "handover", "action"
    ]
    assert items[f"{PART}.policy.approver"]["section"] == 10

    # 知らない値と形のエラー
    with pytest.raises(ValueError):
        answer(policy_problem(), f"{PART}.policy.fallback", "retreat")
    with pytest.raises(ValueError):
        answer(policy_problem(), f"{PART}.autonomous", "yes")


def metric_choices(problem: dict) -> list[str]:
    """
    最良を選ぶ指標の選択肢の値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    values: list[str]
        画面に出す選択肢の値 (並びのまま)
    """
    # questions の choices
    items = {item["id"]: item for item in questions(problem)}
    values = [choice["value"] for choice in
              items[f"{PART}.evaluation.metric"]["choices"]]

    return values


def test_policy_reward_metric() -> None:
    """
    最良を選ぶ指標の報酬 (reward) が方策だけで選べ, 方策の選択肢の先頭に
    なり, 大きいほど良い監視で受け渡すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 方策では先頭, 方策でない効果の見積もりと方策かを答えていない場合
    assert metric_choices(policy_problem())[:2] == ["reward", "loss"]
    uplift = answer(effect_problem(), f"{PART}.autonomous", False)
    assert "reward" not in metric_choices(uplift)
    assert "reward" in metric_choices(effect_problem())
    assert "reward" not in metric_choices(example_problem("総菜を作る量"))

    # 方策で選ぶとエラーが無く, valid/reward を max で監視する
    problem = answer(policy_problem(), f"{PART}.evaluation.metric",
                     "reward")
    errors = [item for item in check(problem) if item["level"] == "error"
              and item["id"] == f"{PART}.evaluation.metric"]
    assert errors == []
    training = handoff(problem)["training"]
    assert (training["monitor"], training["mode"]) == ("valid/reward", "max")

    # 方策でなくなると合わない指標のエラー. 古い loss は今まで通り
    stale = answer(problem, f"{PART}.autonomous", False)
    errors = [item for item in check(stale) if item["level"] == "error"
              and item["id"] == f"{PART}.evaluation.metric"]
    assert len(errors) == 1 and "合いません" in errors[0]["message"]
    old = answer(policy_problem(), f"{PART}.evaluation.metric", "loss")
    assert [item for item in check(old) if item["level"] == "error"
            and item["id"] == f"{PART}.evaluation.metric"] == []
    training = handoff(old)["training"]
    assert (training["monitor"], training["mode"]) == ("valid/loss", "min")


def test_policy_shape_errors() -> None:
    """
    手で書いたファイルの, 方策の答えの形の崩れを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 知らない値, 真偽値でない値, 文字列でない守り, 辞書でない守り
    cases = [
        (["autonomous"], 1, f"{PART}.autonomous"),
        (["collect"], "sim", f"{PART}.collect"),
        (["simulator"], "gazebo3", f"{PART}.simulator"),
        (["policy", "fallback"], "retreat", f"{PART}.policy.fallback"),
        (["policy", "stop"], 3, f"{PART}.policy.stop"),
        (["policy", "fallback_action"], ["0"],
         f"{PART}.policy.fallback_action"),
        (["policy", "fallback_action"], True,
         f"{PART}.policy.fallback_action"),
        (["policy"], "止める", f"{PART}.policy"),
        (["env_id"], 1, f"{PART}.env_id"),
    ]
    for path, value, key in cases:
        problem = copy.deepcopy(policy_problem())
        node = problem["ml"]["parts"][0]
        for name in path[:-1]:
            node = node[name]
        node[path[-1]] = value
        assert errors_of(problem) == [key], key
    problem = copy.deepcopy(policy_problem())
    problem["ml"]["gpu"] = "はい"
    assert errors_of(problem) == ["ml.gpu"]


def test_simulator_choices() -> None:
    """
    シミュレータのその他の選択肢が, Gymnasium の環境の道でもあると読める
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 選択肢の言葉
    items = {item["id"]: item for item in questions(policy_problem())}
    labels = {choice["value"]: choice["label"]
              for choice in items[f"{PART}.simulator"]["choices"]}
    assert "Gymnasium の環境" in labels["other"]


def test_env_id() -> None:
    """
    環境の登録名の問いが方策で今ある記録から集めない場合だけ要り, 形を
    確かめ, 受け渡しと要約に出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 方策で, 集め方が今ある記録でなければ問う (任意の問い)
    items = {item["id"]: item for item in questions(policy_problem())}
    assert items[f"{PART}.env_id"]["applies"]
    assert not items[f"{PART}.env_id"]["required"]
    assert items[f"{PART}.env_id"]["section"] == 5
    logged = answer(policy_problem(), f"{PART}.collect", "log")
    items = {item["id"]: item for item in questions(logged)}
    assert not items[f"{PART}.env_id"]["applies"]
    unanswered = answer(policy_problem(), f"{PART}.collect", None)
    items = {item["id"]: item for item in questions(unanswered)}
    assert items[f"{PART}.env_id"]["applies"]
    items = {item["id"]: item for item in questions(effect_problem())}
    assert not items[f"{PART}.env_id"]["applies"]

    # 答えると受け渡しの policy と要約に出る. 要らなくなると渡さない
    for name in ("CartPole-v1", "ALE/Pong-v5", "Pendulum-v1",
                 "my_package.envs:Arm-v0"):
        problem = answer(policy_problem(), f"{PART}.env_id", name)
        assert not errors_of(problem), name
        assert handoff(problem)["policy"]["env_id"] == name
    assert "方策を学ぶ環境: Gymnasium の my_package.envs:Arm-v0。" in (
        describe(problem)
    )
    problem = answer(problem, f"{PART}.collect", "log")
    assert handoff(problem)["policy"]["env_id"] is None
    assert not any(text.startswith("方策を学ぶ環境")
                   for text in describe(problem))

    # 手で書いた空の文字と空白だけの値は答えていない扱い. 前後の空白は除く
    for raw in ("", "   "):
        problem = copy.deepcopy(policy_problem())
        problem["ml"]["parts"][0]["env_id"] = raw
        assert not errors_of(problem), raw
        assert handoff(problem)["policy"]["env_id"] is None
    problem = copy.deepcopy(policy_problem())
    problem["ml"]["parts"][0]["env_id"] = " CartPole-v1 "
    assert not errors_of(problem)
    assert handoff(problem)["policy"]["env_id"] == "CartPole-v1"

    # 登録名の形でない名前はエラー (名前空間に . は使えない)
    for name in ("Cart Pole", "CartPole-v1;rm", "環境", "a/b/c",
                 "a.b/Env-v0"):
        problem = answer(policy_problem(), f"{PART}.env_id", name)
        assert errors_of(problem) == [f"{PART}.env_id"], name


def test_sample_env_is_told() -> None:
    """
    環境の登録名が空なら, 書き出す環境が見本で, 書き換えるまで学習が
    始まらないことを, 書き出す前の確認で伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # データの集め方に答えていなくても伝える. 登録名を答えるか, 今ある記録
    # から学ぶか, 方策でなければ伝えない
    key = f"{PART}.env_id"
    for collect in ("simulator", "online", None):
        problem = answer(policy_problem(), f"{PART}.collect", collect)
        told = [item for item in check(problem) if item["id"] == key]
        assert [item["level"] for item in told] == ["warning"], collect
        assert "学習は始まりません。" in told[0]["message"]
    for problem in (answer(policy_problem(), key, "CartPole-v1"),
                    answer(policy_problem(), f"{PART}.collect", "log"),
                    effect_problem()):
        assert not [item for item in check(problem) if item["id"] == key]


def test_model_answer_version_ignores_other_answers() -> None:
    """
    モデルの定義の形に効く答えのバージョンが, 形に効かない答えと安全上の
    制約の数の値では替わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # データセットが要らない方策の問題
    problem = answer(policy_problem(), f"{PART}.env_id", "Pendulum-v1")
    assert stage_needs(problem)["data"]["needed"] is False
    before = copy.deepcopy(problem)
    base = model_answer_version(problem)
    assert len(base) == 64

    # 損得の値, 評価の指標, 説明の文, 外れたときの動き, 決める人, 承認,
    # シミュレータ, 課題, 制約の数の値では替わらない
    unchanged = [
        answer(problem, "action.decision",
               {"type": "quantity", "under_cost": 300, "over_cost": 100}),
        answer(problem, f"{PART}.evaluation.metric", "reward"),
        answer(problem, f"{PART}.what", "別の出力"),
        answer(problem, f"{PART}.policy.fallback", "stop"),
        answer(problem, f"{PART}.policy.approver", "別の人"),
        answer(problem, f"{PART}.simulator", "other"),
        answer(problem, f"{PART}.ros2", True),
        answer(problem, "issue.owner", "別の人"),
        answer(problem, "verification.success", "別の成功の基準"),
        answer(problem, f"{PART}.policy.action_limits",
               "行動の下限: -0.2, -0.3\n行動の上限: 0.2, 0.3"),
        answer(problem, f"{PART}.policy.stop",
               "観測の下限: , 0.1\n観測の上限: , 0.5"),
    ]
    for changed in unchanged:
        assert model_answer_version(changed) == base

    # 名前と場所の記録でも替わらない. 元は変えない
    other = copy.deepcopy(problem)
    other["name"] = "別の名前"
    other["project"] = {"path": "/somewhere"}
    assert model_answer_version(other) == base
    assert problem == before


def test_model_answer_version_changes_with_shape() -> None:
    """
    モデルの定義の形に効く答えのバージョンが, 環境と方策かで替わり,
    自作の環境では安全上の制約の要素の数と種類でも替わることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 環境の登録名 (前後の空白は除き, 空白だけは答えていない扱い)
    problem = answer(policy_problem(), f"{PART}.env_id", "Pendulum-v1")
    base = model_answer_version(problem)
    spaced = copy.deepcopy(problem)
    spaced["ml"]["parts"][0]["env_id"] = " Pendulum-v1 "
    assert model_answer_version(spaced) == base
    blank = copy.deepcopy(problem)
    blank["ml"]["parts"][0]["env_id"] = " "
    assert model_answer_version(blank) == model_answer_version(
        policy_problem()
    )

    # 環境と方策かで替わる
    for item in (answer(problem, f"{PART}.env_id", "CartPole-v1"),
                 answer(problem, f"{PART}.env_id", None),
                 answer(problem, f"{PART}.autonomous", False)):
        assert model_answer_version(item) != base

    # 登録名があれば, 制約の要素の数と種類では替わらない (大きさは環境が
    # 決めるため)
    resized = [
        ("policy.action_limits", "行動の下限: -0.5\n行動の上限: 0.5"),
        ("policy.stop", "観測の下限: , 0, 1\n観測の上限: , 0.3, 2"),
        ("policy.action_limits", "選んでよい行動の番号: 0, 1"),
    ]
    for key, value in resized:
        assert model_answer_version(
            answer(problem, f"{PART}.{key}", value)
        ) == base

    # 自作の環境では, 制約の要素の数と種類で替わり, 数の値では替わらない
    own = policy_problem()
    own_base = model_answer_version(own)
    for key, value in resized:
        assert model_answer_version(
            answer(own, f"{PART}.{key}", value)
        ) != own_base
    tightened = answer(own, f"{PART}.policy.action_limits",
                       "行動の下限: -0.2, -0.3\n行動の上限: 0.2, 0.3")
    assert model_answer_version(tightened) == own_base

    # 番号で選ぶ行動は選んでよい番号を変えても替わらない
    picked = answer(own, f"{PART}.policy.action_limits",
                    "選んでよい行動の番号: 0, 1")
    more = answer(own, f"{PART}.policy.action_limits",
                  "選んでよい行動の番号: 0, 1, 2")
    assert model_answer_version(picked) == model_answer_version(more)

    # 制約に答えていなくても求められる
    unanswered = copy.deepcopy(own)
    del unanswered["ml"]["parts"][0]["policy"]
    assert len(model_answer_version(unanswered)) == 64


def test_model_answer_version_of_parts() -> None:
    """
    段に分けた問題では段を選び, 他の段の変化では替わらないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 段を選ばなければ止まり, 段が 1 つの問題と同じ答えなら同じ
    single = answer(policy_problem(), f"{PART}.env_id", "Pendulum-v1")
    chained = add_part(single, "次の段")
    with pytest.raises(ValueError):
        model_answer_version(chained)
    base = model_answer_version(chained, 0)
    assert base == model_answer_version(single)

    # 段を足しても, 他の段を変えても替わらず, 選んだ段の環境で替わる
    assert model_answer_version(add_part(chained, "3 段目"), 0) == base
    other = copy.deepcopy(chained)
    other["ml"]["parts"][1]["what"] = "別の出力"
    assert model_answer_version(other, 0) == base
    changed = copy.deepcopy(chained)
    changed["ml"]["parts"][0]["env_id"] = "CartPole-v1"
    assert model_answer_version(changed, 0) != base


def test_describe_and_version(tmp_path: Path) -> None:
    """
    要約に守りと必要な機能が出て, バージョンを変えずに読み書きできることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 要約
    problem = policy_problem()
    sentences = describe(problem)
    assert any(text.startswith("方策の安全上の制約: 行動の範囲 各関節")
               and "元の制御" in text and "決める人 設備の責任者" in text
               for text in sentences)
    assert "必要な機能: rl、mujoco。" in sentences

    # バージョンは 3, 読み直しても同じ
    assert FORMAT_VERSION == 3
    path = tmp_path / "problem.yaml"
    save_problem(problem, path)
    loaded = load_problem(path)
    assert loaded["format_version"] == 3
    assert handoff(loaded) == handoff(problem)


def test_features_match_ml_found() -> None:
    """
    必要な機能の名前が ML-Found の登録簿にあることを確かめる関数

    ML-Found が入っていなければ飛ばす

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 確かめずに一覧だけ (重いライブラリを読み込まない)
    ml_found = pytest.importorskip("ml_found")
    entries = ml_found.describe_requirements(check=False)
    registered = {entry["name"] for entry in entries}
    names = [item["value"] for item in FEATURES]
    missing = [name for name in names if name not in registered]
    assert not missing, f"ML-Found の登録簿に無い機能: {missing}"


def test_question_lines() -> None:
    """
    問いが答えの欄の形 (multiline) を返し, 名前の問いが 1 行で, 1 行の問い
    の答えの改行は空白になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 全ての問いが真偽値を持ち, 文でない問いは偽
    from ml_quest.questions import ONE_LINE, QUESTIONS

    items = {item["id"]: item for item in questions(policy_problem())}
    assert all(isinstance(item["multiline"], bool) for item in items.values())
    assert not any(item["multiline"] for item in items.values()
                   if item["kind"] != "text")
    kinds = {question["id"]: question["kind"] for question in QUESTIONS}
    assert all(kinds[key] == "text" for key in ONE_LINE)

    # 名前の問いは 1 行, 文の問いは複数行
    for key in (f"{PART}.env_id", f"{PART}.policy.safety_key",
                f"{PART}.evaluation.name", f"{PART}.policy.approver",
                "issue.owner", "issue.kpi.unit"):
        assert items[key]["multiline"] is False, key
    for key in ("issue.pain", f"{PART}.what", f"{PART}.policy.stop",
                "verification.success"):
        assert items[key]["multiline"] is True, key

    # 1 行の問いの改行は空白に, 複数行の問いの改行は残す
    problem = answer(policy_problem(), f"{PART}.policy.approver",
                     "設備の\n責任者")
    assert problem["ml"]["parts"][0]["policy"]["approver"] == "設備の 責任者"
    problem = answer(problem, "issue.pain", "廃棄が多い\n品切れも出る")
    assert problem["issue"]["pain"] == "廃棄が多い\n品切れも出る"
