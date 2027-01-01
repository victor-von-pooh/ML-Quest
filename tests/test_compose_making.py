"""
乱数から新しいものを作る課題を見分け, 学習を長くして書き出すことを確認するテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import yaml

from composed import FORMULAS, composed
from ml_quest import answer, make_project, next_steps
from ml_quest.compose import read_compose
from ml_quest.compose_length import (
    EPOCH_LIMITS, MAKING_UPDATES, STEPS, UPDATES, epoch_count
)
from ml_quest.compose_making import makes_new
from ml_quest.questions import PART
from test_compose_latents import flowing, latent_problem

# 8 つの山に散らばる点を, 式で作ったデータ
PEAKS = """角 = 2 * pi * randint(8, 512) / 8
本物 = 2 * stack(cos(角), sin(角), dim=1) + 0.1 * normal(512, 2)
"""

# 乱数から新しいものを作る課題の, 使うもの, 小さくするもの, 学習の後に使う値
MAKING = {
    "flow matching": (PEAKS + """元 = normal(512, 2)
t = uniform(512, 1)
途中 = (1 - t) * 元 + t * 本物
V: モデル 途中, t -> 2
作る: 50 回, 始め normal(2000, 2), 次 作る + V(作る, step / 50 * ones(2000, 1)) / 50
""", "向き: mse(V(途中, t), 本物 - 元)", "作った点: 作る[-1]"),
    "拡散": (PEAKS + """t = uniform(512, 1)
雑音 = normal(512, 2)
途中 = cos(pi / 2 * t) * 本物 + sin(pi / 2 * t) * 雑音
E: モデル 途中, t -> 2
今 = 1 - step / 100
作る: 100 回, 始め 1.5 * normal(2000, 2), 次 作る - E(作る, 今 * ones(2000, 1)) / 100
""", "雑音を当てる: mse(E(途中, t), 雑音)", "作った点: 作る[-1]"),
    "GAN": (PEAKS + """z = normal(512, 8)
G: モデル z -> 2
C: モデル 本物 -> 1
偽 = G(z)
""", """見分ける (C だけ): mean(softplus(-C(本物))) + mean(softplus(C(偽)))
作る (G だけ): mean(softplus(-C(偽)))""", "作った点: 偽"),
    "勾配の罰則つきの GAN": (PEAKS + """z = normal(512, 8)
G: モデル z -> 2
C: モデル 本物 -> 1
偽 = G(z)
割合 = uniform_noise(z[:, :1])
間 = 割合 * 本物 + (1 - 割合) * 偽
""", """見分ける (C だけ): mean(C(偽)) - mean(C(本物))
罰則 (C だけ): 10 * mean((norm(d(C(間), 間), dim=1) - 1)^2)
作る (G だけ): -mean(C(偽))""", "作った点: 偽"),
    "種類を選べる GAN": (PEAKS + """z = normal(512, 8)
種類 = one_hot(randint(8, 512), 8)
G: モデル 16 -> 2
C: モデル 本物 -> 1
偽 = G(cat(z, 種類, dim=1))
""", """見分ける (C だけ): mean(softplus(-C(本物))) + mean(softplus(C(偽)))
作る (G だけ): mean(softplus(-C(偽)))""", "作った点: 偽"),
    "VAE": ("""E: モデル image -> 平均 8, 広がり 8
G: モデル 8 -> image と同じ
潜在 = 平均 + exp(広がり / 2) * noise(平均)
""", """戻す: 100 * mse(G(潜在), image)
散らばり: mean(平均^2 + exp(広がり) - 広がり)""",
            "新しい画像: G(normal(16, 8))"),
    "伏せた所を順に埋める": ("""列 = 2 * cat(c1, c2, c3, c4, dim=1) - 1
伏せる = uniform_noise(列) < uniform_noise(c1)
見える = where(伏せる, 0 * 列, 列)
G: モデル 見える -> 4
順 = argsort(uniform(500, 4))
引く = 2 * where(uniform(500, 4) < sigmoid(G(作る)), 1, 0) - 1
作る: 4 回, 始め zeros(500, 4), 次 where(順 == step, 引く, 作る)
""", "当てる: mean(where(伏せる, softplus(-列 * G(見える)), 0))",
                             "作った列: 作る[-1]"),
    "潜在表現": (flowing(), "流れ: mean((V(x, t) - (e - z))^2)",
                 "作った画像: Dec(r[-1])"),
    "重みの平均で作る": (
        flowing() + "\nS: モデル, V を 0.01 で追う\n"
        "m: 4 回, 始め noise(z), 次 m - S(m, 1 - step / 4) / 4",
        "流れ: mean((V(x, t) - (e - z))^2)", "作った画像: Dec(m[-1])"
    )
}

# 学習に乱数を使っても, 乱数から新しいものは作らない課題
USING = {
    "雑音を足して学ぶ": ("""f: モデル image -> 1
揺らした = image + 0.1 * noise(image)
""", "合わせる: mse(f(揺らした), age)", "年齢 (age と並べる): f(image)"),
    "データで学んだ後に乱数を渡して試す": (
        "f: モデル image -> 1", "合わせる: mse(f(image), age)",
        "試した値: f(noise(image))"
    ),
    "雑音を取る": ("""f: モデル image -> image と同じ
揺らした = image + 0.1 * noise(image)
""", "戻す: mse(f(揺らした), image)", "戻した画像: f(揺らした)"),
    "重さを毎回変えて動かし方を学ぶ": ("""重さ = 1 + 0.2 * uniform(256, 1)
P: モデル 1 -> 1
s: 20 回, 始め normal(256, 1), 次 s + P(s) / 重さ + 0.01 * step
""", "真ん中へ: mean(s^2)", "動き: s"),
    "手本に雑音を足してまねる": ("""P: モデル 1 -> 1
揺らした = age + 0.1 * noise(age)
s: 20 回, 始め uniform(64, 1), 次 s + 0.1 * P(s)
""", "まねる: mse(P(揺らした), -age)", "動き: s"),
    "電波を作って向きを当てる": ("""向き = uniform(256, 1)
電波 = sin(向き * reshape(arange(8), 1, 8)) + 0.1 * normal(256, 8)
f: モデル 電波 -> 1
""", "ずれ: mse(f(電波), 向き)", "推定した向き (電波 を渡す): f(電波)"),
    "乱数の点で式を写す": ("""x = normal(256, 1)
f: モデル x -> 1
""", "ずれ: mse(f(x), sin(3 * x))", "写した値: f(x)"),
    "大きいモデルを写す": ("""x = normal(256, 4)
T: モデル x -> 1, 幅 64
S: モデル x -> 1, 幅 8
""", """教える (T だけ): mse(T(x), sum(x, dim=1, keepdim=True))
写す (S だけ): mse(S(x), stop(T(x)))""", "写した値: S(x)"),
    "伏せた所を当てる": ("""f: モデル image -> image と同じ
見える = where(uniform_noise(image) < 0.5, 0, image)
""", "当てる: mse(f(見える), image)", "埋めた画像: f(見える)"),
    "決まった絵を育てる": ("""種 = reshape(one_hot(12, 25), 1, 1, 5, 5)
R: モデル 1 x 5 x 5 -> 1 x 5 x 5, 1 マス先まで
s: 5 回, 始め 種, 次 s + R(s) * (uniform(1, 1, 5, 5) < 0.5) * (step < 9)
""", "絵: mse(s[-1], ones(1, 1, 5, 5))", "育つ様子: s[:, 0, 0]")
}


def is_making(names: str, terms: str, uses: Optional[str]) -> bool:
    """
    書いた 3 つの欄を読んで, 乱数から作る課題かを返す関数

    Parameters
    ----------
    names: str
        式で使うもの
    terms: str
        小さくするもの
    uses: Optional[str]
        学習の後に使う値

    Returns
    ----------
    making: bool
        乱数から作る課題か
    """
    data = {"image": [3, 64, 64], "age": [1],
            **{f"c{column}": [1] for column in range(1, 5)}}
    reading = read_compose(names, terms, None, data, uses=uses)
    assert reading.faults == []

    return makes_new(reading)


@pytest.mark.parametrize("name", MAKING)
def test_making_is_found(name: str) -> None:
    """
    乱数から新しいものを作る課題は, 作り方と書き方が違っても見分ける
    """
    assert is_making(*MAKING[name])


@pytest.mark.parametrize(("name", "uses"), [
    ("GAN", None), ("VAE", "戻した画像: G(平均)"),
    ("潜在表現", "戻した画像: Dec(z)")
])
def test_unused_making_is_not_found(name: str, uses: Optional[str]) -> None:
    """
    学習の後に使う値に, 乱数から作ったものを書いていなければ含めない
    """
    assert not is_making(*MAKING[name][:2], uses)


@pytest.mark.parametrize("name", USING)
def test_using_noise_is_not_making(name: str) -> None:
    """
    雑音を足すだけの課題, 式で作ったデータで学ぶ課題, 動かし方を学ぶ課題は含めない
    """
    assert not is_making(*USING[name])


def test_other_problems_are_not_making() -> None:
    """
    種類の違う課題の答えのうち, 乱数から作る課題は無い
    """
    for name in ("heat", "layout", "matrix", "cart", "complex", "squeeze"):
        names, terms, _, uses, *_ = (*FORMULAS[name], None, None)
        assert not is_making(names, terms, uses)


def written(problem: dict, root: Path) -> tuple[dict, str, str]:
    """
    書き出した設定と, その文と, 学習の段階ですることの画面の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        書き出す場所

    Returns
    ----------
    config: dict
        設定
    text: str
        設定のファイルの中身
    step: str
        画面の文
    """
    make_project(problem, root)
    text = (root / "configs/default/train.yaml").read_text(encoding="utf-8")
    step = next(step["text"] for step in next_steps(problem)
                if step["stage"] == "train")

    return yaml.safe_load(text), text, step


def test_making_is_trained_longer(tmp_path: Path) -> None:
    """
    データの無い課題は, 乱数から作るときだけ更新の回数を増やし, 長くした理由と短く
    する所を, 設定と画面に書く
    """
    lengths = {}
    for name, (names, terms, uses) in (
        ("making", MAKING["GAN"]), ("using", USING["電波を作って向きを当てる"])
    ):
        problem = composed("heat", None, tmp_path)
        for part, text in (("names", names), ("terms", terms),
                           ("measures", None), ("uses", uses)):
            problem = answer(problem, f"{PART}.compose.{part}", text)
        config, text, step = written(problem, tmp_path / name)
        lengths[name] = config["trainer"]["epochs"] * config["compose"].get(
            "steps", STEPS
        )
        hint = config.get("hints", {}).get("trainer", {}).get("epochs", "")
        told = ["約 1 万回" in step, "# 更新の回数が約 1 万回" in text,
                "約 1 万回" in hint]
        assert told == [name == "making"] * 3
        assert "少なければ" not in step + text
        assert ("「調整する」でエポック数を減らして" in step) == told[0]
    assert lengths == {"making": MAKING_UPDATES, "using": UPDATES}


def test_making_from_data_is_trained_longer(tmp_path: Path) -> None:
    """
    データのある課題も同じ回数を目安にし, 件数が少なければエポック数の上限で止める
    """
    most = EPOCH_LIMITS[1]
    assert epoch_count(700, MAKING_UPDATES) * 11 == 10010
    assert epoch_count(168, MAKING_UPDATES) == epoch_count(168) == most
    problem = latent_problem(tmp_path, flowing(), count=1000)
    config, text, step = written(problem, tmp_path / "project")
    assert config["trainer"]["epochs"] == epoch_count(700, MAKING_UPDATES)
    hint = config["hints"]["trainer"]["epochs"]
    assert all("(データが少なければ 1,000 エポックまで)" in words
               for words in (text, step, hint))
    assert hint == (
        "乱数から新しいものを作る課題は、学習が短いと、形になる前に終わることがあ"
        "ります。初めの値は、更新の回数が約 1 万回になるようにしてあります (デー"
        "タが少なければ 1,000 エポックまで)。早く結果を見たいときは減らしてくださ"
        "い。"
    )
    assert max(map(len, text.splitlines())) < 80
    problem = answer(problem, f"{PART}.compose.uses", "戻した画像: Dec(z)")
    config, text, step = written(problem, tmp_path / "plain")
    assert config["trainer"]["epochs"] == epoch_count(700)
    assert "1 万回" not in text + step and "hints" not in config
