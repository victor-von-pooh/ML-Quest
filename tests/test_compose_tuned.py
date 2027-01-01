"""
言語モデルを調整した実験の結論で, 値が何を見たもので, 書く文の中身は確かめてい
ないことを伝えるテスト
"""

from pathlib import Path
from typing import Optional

import pytest

from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_language_drafts import DRAFTS, TALKS, draft_of
from ml_quest.compose_tuned import tuned_rows
from ml_quest.verdict import Verdict
from ml_quest.verdict_files import read_verdict
from test_composed import aim, tables, write_run

# データの列の名前
COLUMNS = ("question", "answer", "chosen", "rejected", "text", "label")

# 調整したモデルが, 学習の前と後に書いた文の表
WRITTEN = "evaluations/written_test.json"

# 学習するモデル
POLICY = "policy: 学習済みのモデル Qwen/Q, LoRA 8"

# 例の種類から, 近づける相手の呼び名
NAMES = {"answers": "正解の文", "preference": "選ばれた返事",
         "distill": "教師のモデル", "texts": "データの文"}


def config_of(names: str, terms: str, measures: Optional[str] = None) -> dict:
    """
    3 つの欄の答えから, 実験の設定の形を作る関数

    Parameters
    ----------
    names: str
        使うもの
    terms: str
        小さくする式と条件
    measures: Optional[str] = None
        確認に使う値

    Returns
    ----------
    config: dict
        compose と data の節
    """
    reading = read_compose(names, terms, measures,
                           {name: [1] for name in COLUMNS})
    assert reading.faults == []
    config = {"compose": compose_config(reading),
              "data": {"names": {name: name for name in COLUMNS}}}

    return config


@pytest.mark.parametrize("talks", [None, {"chosen": False, "rejected": False}])
@pytest.mark.parametrize("kind", DRAFTS)
def test_drafts_are_named(kind: str, talks: Optional[dict]) -> None:
    """
    画面に入る例は, どれも近づける相手の呼び名が決まることを確かめる関数

    Parameters
    ----------
    kind: str
        例の種類
    talks: Optional[dict]
        会話の入った列 (無ければ None)

    Returns
    ----------
    None
    """
    draft = draft_of(kind, talks)
    toward = NAMES[kind if talks is None or kind != "texts" else "answers"]
    assert set(TALKS) == set(NAMES)
    assert tuned_rows(config_of(
        draft["names"], draft["terms"], draft["measures"]
    )) == [{"toward": toward}]


@pytest.mark.parametrize(("names", "terms", "toward"), [
    # 問いの続きと, 文だけの続きを一緒に学ぶ (比べてはいない)
    ("qa: 文 question に続けて answer\ndoc: 文 text\n" + POLICY,
     "差: ce(policy(qa, qa_mask), qa_labels) "
     "+ ce(policy(doc, doc_mask), doc_labels)", "正解の文"),
    # 差を途中の量に書いた組
    ("a: 文 question に続けて chosen\nb: 文 question に続けて rejected\n"
     + POLICY + "\n差 = logp(policy(a, a_mask), a_labels) "
     "- logp(policy(b, b_mask), b_labels)", "選好: mean(softplus(-差))",
     "選ばれた返事"),
    # 良し悪しの印を掛けると, 悪い返事からは遠ざかる
    ("qa: 文 question に続けて answer\n" + POLICY,
     "選好: mean(softplus(-label * logp(policy(qa, qa_mask), qa_labels)))",
     ""),
])
def test_written_forms_are_named(
    names: str, terms: str, toward: str
) -> None:
    """
    例から書き替えた式でも, 近づける相手を取り違えないことを確かめる関数

    Parameters
    ----------
    names: str
        使うもの
    terms: str
        小さくする式
    toward: str
        近づける相手の呼び名 (1 つの語で言えなければ空)

    Returns
    ----------
    None
    """
    assert tuned_rows(config_of(names, terms)) == [{"toward": toward}]


def judged(
    run_dir: Path, rows: list[dict], measures: Optional[dict] = None
) -> Verdict:
    """
    選ばれた答えと選ばれなかった答えの組で調整し, 文を書かせた実験を作って, 結論
    を読む関数

    Parameters
    ----------
    run_dir: Path
        実験を書く場所
    rows: list[dict]
        式ごとの値の表の行
    measures: Optional[dict] = None
        測る値 (tables と同じ形)

    Returns
    ----------
    verdict: Verdict
        結論
    """
    run_dir.mkdir()
    draft = DRAFTS["preference"]
    write_run(run_dir, tables(rows, measures), config_of(
        draft["names"], draft["terms"], draft["measures"]
    )["compose"])
    (run_dir / WRITTEN).write_text("{}", encoding="utf-8")
    verdict = read_verdict(run_dir)

    return verdict


def test_verdict_tells_content_is_unseen(tmp_path: Path) -> None:
    """
    言語モデルが文を書いた実験の結論のすぐ後に, 中身を確かめていないことを出し,
    ほかの実験では出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = [aim("選好", 0.0003, 0.6931), aim("選ばれた答え", 0.0354, 2.1636)]
    share = "選ばれた答えの方が出やすくなった割合"
    told = ("この値は、選ばれた返事と同じ言い方に近づいたかを見たもので、モデル"
            "が書く文の中身が正しいかは見ていません。")
    verdict = judged(tmp_path / "a", rows, {share: ("higher", 1.0, 0.0, 1.0)})
    assert verdict.title == "既知の最良の値に届きました"
    assert verdict.text.startswith(
        f"「{share}」は既知の最良の値に届きました。{told}"
    )

    # 学習の前と後に書いた文の表が無いのは, 言語モデルを調整していない実験
    (tmp_path / "a" / WRITTEN).unlink()
    plain = read_verdict(tmp_path / "a")
    assert (plain.title, plain.level) == (verdict.title, verdict.level)
    assert plain.text == verdict.text.replace(told, "")

    # 比べた値が 2 つなら, 1 つの値だけのことに読めないようにする
    assert "良い値です。これらの値は、選ばれた返事と" in (
        judged(tmp_path / "b", rows).text
    )

    # 値が数にならなければ, 何を見た値かは言わない
    assert "中身" not in judged(tmp_path / "c", [
        aim("選好", None, 0.6931)
    ]).text


def test_broken_config_is_not_told(tmp_path: Path) -> None:
    """
    実験の設定を読めなくても, 結論を止めないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = [aim("選好", 0.0003, 0.6931)]
    assert "中身" in judged(tmp_path / "a", rows).text
    for text in ("compose: [", "compose: 3", "compose: {sequences: 3}"):
        (tmp_path / "a/config.yaml").write_text(text, encoding="utf-8")
        assert read_verdict(tmp_path / "a").text.startswith(
            "「選好」は学習前より良い値です。値は"
        )


def test_no_texts_no_rows() -> None:
    """
    文の行の無い課題と, 設定の無い実験では, 何も作らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    field = {"compose": {"terms": {"式": {"formula": "d(u, x) == 0"}}}}
    for config in (None, {}, {"compose": None}, field):
        assert tuned_rows(config) == []
