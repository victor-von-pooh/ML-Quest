"""
モデルを学習する課題の書き出しで, Adam が勾配の大きさを覚える長さを短くすること
を確認するテスト
"""

from pathlib import Path

import pytest
import yaml

from composed import FORMULAS, composed
from ml_quest import answer, make_project
from ml_quest.compose import read_compose
from ml_quest.compose_skeleton import forgets_fast
from ml_quest.questions import PART
from speaking import tuned, write_talks
from test_compose_making import MAKING

# 書き出す値. 2 つ目は約 100 回分
BETAS = [0.9, 0.99]

# 手を選ぶモデルの名前の行. 選んだ手で, 報酬が変わる
CHOICES = '''\
方策: モデル 2 -> 2
x = 2 * uniform(16, 2) - 1
選んだ = pick(方策(x))
報酬 = (選んだ == 1) * x[:, 0]
選びやすさ = sum(log_softmax(方策(x)) * one_hot(選んだ, 2), dim=1)\
'''


def written(problem: dict, root: Path) -> tuple[dict, str, str]:
    """
    書き出した Optimizer の引数と, 設定の文と, 学習の段階の説明を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        書き出す場所

    Returns
    ----------
    params: dict
        Optimizer の引数
    text: str
        設定のファイルの中身
    guide: str
        README.md の中身
    """
    make_project(problem, root)
    text = (root / "configs/default/train.yaml").read_text(encoding="utf-8")
    guide = (root / "README.md").read_text(encoding="utf-8")

    return yaml.safe_load(text)["optimizer"]["params"], text, guide


@pytest.mark.parametrize(("name", "short"), [
    # モデルを学習する課題と, 値だけを直接求める課題
    ("spring", True), ("layout", False), ("matrix", False)
])
def test_memory_is_written(name: str, short: bool, tmp_path: Path) -> None:
    """
    モデルを学習する課題だけで, 覚える長さと, いつ戻すかを, 設定と説明に書く
    """
    params, text, guide = written(composed(name), tmp_path / "project")
    assert params.get("betas") == (BETAS if short else None)
    assert ("0.999 に戻す" in text) == ("0.999 に戻す" in guide) == short
    assert "\n\nscheduler:\n" in text


def test_memory_of_rivals_is_kept(tmp_path: Path) -> None:
    """
    2 つのモデルを競わせる課題では変えない
    """
    problem = composed("heat")
    names, terms, uses = MAKING["GAN"]
    for part, text in (("names", names), ("terms", terms),
                       ("measures", None), ("uses", uses)):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    assert "betas" not in written(problem, tmp_path / "project")[0]


def test_memory_of_language_models_is_kept(tmp_path: Path) -> None:
    """
    学習済みの言語モデルを調整する課題では変えない
    """
    problem = tuned("answers", write_talks(tmp_path, count=60),
                    tmp_path / "copies", "Qwen/Small")
    assert "betas" not in written(problem, tmp_path / "project")[0]


@pytest.mark.parametrize(("names", "terms", "short"), [
    # モデルと値を一緒に求める課題. 学習しないモデルだけなら, 値を求める課題
    (FORMULAS["spring"][0].replace("正解", "k: 求める 1\n正解"),
     "揺れ: d(u, t, t) = -k * u\n始め: u(0) = 1", True),
    ("z: 求める 1 x 3 x 224 x 224\nE: 学習済みのモデル facebook/dinov2-small",
     "特徴: mean(E(z)^2)", False),

    # 引いた手の良し悪しで学ぶ課題と, 手を引かずに報酬の平均を直に大きくする課題
    (CHOICES, "報酬を増やす: -mean(選びやすさ * 報酬)", False),
    (CHOICES, "報酬を増やす: -mean(softmax(方策(x))[:, 1] * x[:, 0])", True)
])
def test_memory_depends_on_what_learns(
    names: str, terms: str, short: bool
) -> None:
    """
    学習するモデルが 1 つでもあれば短くし, 値だけを動かす課題と, 引いた手の良し
    悪しで学ぶ課題では変えない
    """
    reading = read_compose(names, terms)
    assert reading.faults == []
    assert forgets_fast(reading) == short
