"""
役割「式で組み立てる」の, 相手を追うモデルの形の決め方と, 直す所の文を確認する
テスト
"""

import inspect
from typing import Optional

import pytest

from composed import FORMULAS, composed
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_follow import DEFAULT_SIZES
from ml_quest.compose_lines import Reading
from ml_quest.compose_role import read_composed
from ml_quest.compose_skeleton import network_rows

# 雑音から作るモデル G と, 見分けるモデル C (T の行と式は, テストごとに足す)
NAMES = """
z = normal(64, 8)
w = normal(64, 5)
G: モデル 8 -> 2, 幅 64, 深さ 2
C: モデル 2 -> 1
"""
TERMS = """
作る (G だけ): mean(softplus(-C(G(z))))
見分ける (C だけ): mean(softplus(C(G(z))))
"""


def read(line: str, measure: str = "mean(T(z))", names: str = NAMES,
         data: Optional[dict] = None) -> Reading:
    """
    追うモデル T の行を足して読む関数

    Parameters
    ----------
    line: str
        T の行
    measure: str = "mean(T(z))"
        T を使う式
    names: str = NAMES
        ほかの行
    data: Optional[dict] = None
        データの名前から, 1 件の形

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(names + line, TERMS, f"値: {measure}", data)

    return reading


@pytest.mark.parametrize("line", [
    "T: モデル, G を 0.01 で追う",
    "T: モデル 8 -> 2, G を 0.01 で追う",
    "T: モデル z -> 2, 幅 64, G を 0.01 で追う",
    "T: モデル z -> slow 2, 幅 64, 深さ 2, G を 0.01 で追う",
])
def test_follower_takes_shape_of_leader(line: str) -> None:
    """
    追うモデルは, 形を省いても書いても, 相手と同じ形になる
    """
    reading = read(line)
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.networks["T"]["copies"] == "G"
    model = compose_config(reading)["models"]["T"]
    assert (model["follows"], model["rate"]) == ("G", 0.01)


def test_follower_has_no_definition_of_its_own() -> None:
    """
    追うモデルの定義は, 相手の定義と同じファイル. 相手の幅を後で直しても,
    形がずれない
    """
    problem = composed("average")
    rows = network_rows(problem, read_composed(problem))
    assert rows["G"]["spec"] == "models/G.yaml"
    assert rows["T"] == {"copies": "G"}

    # 追うモデルを追っても, 初めの相手の定義
    names = NAMES + "U: モデル, G を 0.1 で追う\n"
    reading = read("T: モデル, U を 0.01 で追う", names=names)
    assert reading.faults == []
    assert network_rows(problem, reading)["T"] == {"copies": "G"}


@pytest.mark.parametrize(("line", "text", "example"), [
    ("T: モデル 8 -> 2, 幅 64, 深さ 3, G を 0.01 で追う",
     "違う所: 深さ (T は 3、G は 2)。", "T: モデル 8 -> 2, G を 0.01 で追う"),
    ("T: モデル, 幅 32, G を 0.01 で追う",
     "違う所: 幅 (T は 32、G は 64)。", "T: モデル, G を 0.01 で追う"),
    ("T: モデル 8 -> 2, 複素数, G を 0.01 で追う",
     "違う所: 複素数 (T だけに書いてある)。",
     "T: モデル 8 -> 2, G を 0.01 で追う"),
    ("T: モデル 8 -> 複素数 2, G を 0.01 で追う",
     "違う所: 出すものの種類 (T は複素数、G は実数)。",
     "T: モデル, G を 0.01 で追う"),
    ("T: モデル, 重み w.pt, G を 0.01 で追う", "違う所: 始めの重み",
     "T: モデル, G を 0.01 で追う"),
    ("T: モデル 8 -> 3, 幅 32, G を 0.01 で追う",
     "違う所: 幅 (T は 32、G は 64)。", "T: モデル 8 -> 3, G を 0.01 で追う"),
    ("T: モデル 8 -> 3, G を 0.01 で追う",
     "違う所: 出すものの大きさ (T は 3、G は 2)。",
     "T: モデル, G を 0.01 で追う"),
    ("T: モデル w -> 2, G を 0.01 で追う",
     "違う所: 受け取るものの大きさ (T は 5、G は 8)。", ""),
    ("T: モデル (4, 4) -> 2, G を 0.01 で追う",
     "違う所: 受け取るものの数 (T は 2 つ、G は 1 つ)。",
     "T: モデル, G を 0.01 で追う"),
    ("T: モデル 8 -> a 1, b 1, G を 0.01 で追う",
     "T(…)[0] のように、G の行に書いた順の番号", "T: モデル, G を 0.01 で追う"),
    ("T: モデル, 固定, G を 0.01 で追う", "「固定」にはできません。",
     "T: モデル, G を 0.01 で追う"),
])
def test_different_shape_is_told(line: str, text: str, example: str) -> None:
    """
    相手と違う形を書いたら, 違う所と直した行を伝える
    """
    faults = [fault for fault in read(line).faults if fault.field == "names"]
    assert len(faults) == 1 and faults[0].text == line
    assert text in faults[0].message
    assert faults[0].example == example

    # 直した行で書くと, その文は消える
    if example:
        assert not any(text in fault.message for fault in read(example).faults)


@pytest.mark.parametrize("leader", [
    "G: モデル 複素数 8 -> 複素数 2", "G: モデル 8 -> 2, 複素数",
])
@pytest.mark.parametrize("line", [
    "T: モデル, G を 0.01 で追う",
    "T: モデル 8 -> 2, G を 0.01 で追う",
    "T: モデル 複素数 z -> 複素数 slow 2, G を 0.01 で追う",
    "T: モデル z -> slow 2, 複素数, G を 0.01 で追う",
])
def test_follower_of_complex_model(leader: str, line: str) -> None:
    """
    複素数のモデルを追うモデルは, 複素数と書いても省いても, 相手と同じ形になる
    """
    names = f"""
z = complex(normal(64, 8), normal(64, 8))
{leader}
H: モデル 2 -> 1
{line}
"""
    slow = "slow" if "slow" in line else "T(z)"
    terms = "近さ: mean(abs(G(z))^2) + mean(H(real({}))^2)"
    reading = read_compose(names, terms.format(slow))
    assert [fault.sentence for fault in reading.faults] == []
    ports = reading.networks["G"]
    assert all(port["complex"] for part in ("inputs", "outputs")
               for port in ports[part].values())

    # 追うモデルが出すものも複素数と分かり, 実数のモデルには渡せない
    reading = read_compose(names, terms.format(slow).replace("real", ""))
    assert [fault.text for fault in reading.faults] == ["H: モデル 2 -> 1"]


def test_complex_passed_to_follower_is_told() -> None:
    """
    追うモデルだけに複素数を渡しても, 形を決める相手の行で伝える
    """
    fault, = read("T: モデル 8 -> 2, G を 0.01 で追う",
                  "mean(T(complex(z, z)))").faults
    assert fault.text == "G: モデル 8 -> 2, 幅 64, 深さ 2"
    assert "「G: モデル 複素数 8 -> 2, 幅 64, 深さ 2」と書きます" in (
        fault.message
    )


def test_default_size_of_leader_is_told() -> None:
    """
    相手の幅と深さを書いていないときは, 書かなかったときの値と比べる
    """
    names = NAMES.replace(", 幅 64, 深さ 2", "")
    fault, = read("T: モデル, 深さ 2, G を 0.01 で追う", names=names).faults
    assert "深さ (T は 2、G は書いていないので 3)" in fault.message
    assert read("T: モデル, 深さ 3, G を 0.01 で追う", names=names).faults == []


def test_default_sizes_of_modelcontrol() -> None:
    """
    書かなかったときの幅と深さは, 定義を書く ML-ModelControl と同じ
    """
    control = pytest.importorskip("ml_modelcontrol")
    rows = inspect.signature(control.default_spec).parameters
    assert {key: rows[key].default for key in DEFAULT_SIZES} == DEFAULT_SIZES


@pytest.mark.parametrize("line", [
    "G: モデル, T を 0.1 で追う", "G: モデル, U を 0.1 で追う\nU: モデル, T を "
    "0.1 で追う",
])
def test_followers_without_learner_are_told(line: str) -> None:
    """
    追う相手をたどっても重みを学ぶモデルに着かなければ伝え, 書き出しの途中で
    繰り返しが終わらなくなることも無い
    """
    names = NAMES.replace("G: モデル 8 -> 2, 幅 64, 深さ 2", line)
    reading = read("T: モデル, G を 0.01 で追う", names=names)
    assert "重みを学ぶモデルがありません (" in reading.faults[-1].message
    rows = network_rows(composed("average"), reading)
    assert "copies" in rows["T"]


def test_fixed_leader_is_told() -> None:
    """
    固定したモデルは重みが変わらないので, 追う相手にできない
    """
    names = NAMES + "F: モデル 8 -> 2, 固定\n"
    fault, = read("T: モデル, F を 0.01 で追う", names=names).faults
    assert "モデル F は固定で、重みが変わりません。" in fault.message


@pytest.mark.parametrize("line,text,example", [
    ("T: モデル, policy を 0.01 で追う", "", ""),
    ("T: モデル, policy を 0.01 で追う, 幅 32", "書けません",
     "T: モデル, policy を 0.01 で追う"),
    ("T: モデル 8 -> 2, policy を 0.01 で追う", "書けません",
     "T: モデル, policy を 0.01 で追う"),
    ("base: policy の調整の前\nT: モデル, base を 0.01 で追う",
     "調整の前のモデルで、重みが変わりません", ""),
])
@pytest.mark.parametrize("option", ["", ", LoRA 8"])
def test_follower_of_ready_made_model(
    line: str, text: str, example: str, option: str
) -> None:
    """
    学習済みのモデルを追うモデルには形を書けず, 調整の前のモデルは追えない
    """
    reading = read_compose(
        "qa: 文 question に続けて answer\n"
        f"policy: 学習済みのモデル Qwen/Qwen3-0.6B{option}\n{line}",
        "近づける: kl(T(qa, qa_mask), policy(qa, qa_mask))", None,
        {"question": [1], "answer": [1]}
    )
    if not text:
        assert [fault.sentence for fault in reading.faults] == []
        return
    assert [fault.example for fault in reading.faults] == [example]
    assert text in reading.faults[0].sentence


def test_passed_size_is_told() -> None:
    """
    追うモデルに渡す値の大きさも, 相手が受け取る大きさと比べる. つなぐ向きを
    書き忘れた値なら, 向きの書き方を伝える
    """
    line = "T: モデル, G を 0.01 で追う"
    fault, = read(line, "mean(T(w))").faults
    assert "渡している値 w の 1 件の大きさは 5 なので、合いません。" in (
        fault.message
    )
    fault, = read(line, "mean(T(cat(z[:, 0:4], z[:, 4:8])))").faults
    assert ", dim=1)」と書くと、1 件ごとに並びます。" in fault.message
    fault, = read(line, "mean(T(stack(z[:, 0:4], z[:, 4:8])))").faults
    assert "「cat(z[:, 0:4], z[:, 4:8], dim=1)」と書くと、1 件ごとに" in (
        fault.message
    )


def test_images_of_other_sizes_are_accepted() -> None:
    """
    画像を受け取るモデルは縦と横が違っても使えるので, 切り出した小さい画像を
    追うモデルに渡せる. チャンネルの数が違えば伝える
    """
    names = """
大 = uniform(16, 3, 32, 32)
小 = 大[:, :, 0:16, 0:16]
G: モデル 3 x 32 x 32 -> 2
C: モデル 2 -> 1
"""
    terms = TERMS.replace("z", "大")
    for size, count in [("3 x 16 x 16", 0), ("1 x 16 x 16", 1)]:
        reading = read_compose(
            f"{names}T: モデル {size} -> 2, G を 0.01 で追う", terms,
            "値: mean(T(小))"
        )
        assert len(reading.faults) == count


@pytest.mark.parametrize("shape", [[3, 16, 16], None])
def test_data_names_can_be_passed(shape: Optional[list]) -> None:
    """
    入れたデータを受け取る追うモデルは, データの形が決まらなくても書ける
    """
    reading = read_compose(
        "E: モデル image -> 8, 深さ 2\nT: モデル image -> 8, E を 0.01 で追う",
        "近さ: mse(E(image), T(image)) + mean(E(image)^2)", None,
        {"image": shape}
    )
    assert [fault.sentence for fault in reading.faults + reading.unfit] == []


def test_other_tasks_are_unchanged() -> None:
    """
    追うモデルの無い課題では, モデルが 1 つずつ自分の定義を持つ
    """
    assert not any("追う" in names for key, (names, *_) in FORMULAS.items()
                   if key != "average")
    problem = composed("heat")
    rows = network_rows(problem, read_composed(problem))
    assert all("spec" in row and "copies" not in row for row in rows.values())
