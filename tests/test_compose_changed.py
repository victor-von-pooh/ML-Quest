"""
式で学習した実験の後に, 問題の式か数が変わったと言い切れるかのテスト
(ML-Dashboard と ML-Provide はこの判定を呼ぶ)
"""

import shutil
from itertools import permutations
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from ml_quest import (
    add_part, compose_changed, make_project, new_problem, part_problem,
    save_problem
)
from ml_quest.compose import compose_config
from ml_quest.compose_changed import (
    changed_since, copied_parts, problem_parts, used_parts
)
from ml_quest.compose_role import read_composed
from ml_quest.problem import set_value

# 式で組み立てる問題の, 変える前の 4 つの欄の答えと, 説明の答え
WRITTEN = {
    "names": "前 = x の 1 行前\nf: モデル 前 -> 1, 幅 16\n予測 = 2 * f(前)",
    "terms": "差: mse(予測, x)\n上限: 0.5 * mean(予測^2)",
    "measures": "ずれ (小さいほど良い): mean(abs(予測 - x))",
    "uses": "次の値 (x と並べる): 予測",
    "what": "次の x の値"
}

# 調整する言語モデルの行
TUNED = "学習済みのモデル Qwen/Qwen2.5-0.5B-Instruct, LoRA 8"


@pytest.fixture(autouse=True)
def clear_copies() -> None:
    """
    テストごとに, 読み取りの結果のキャッシュを空にする関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    copied_parts.cache_clear()
    used_parts.cache_clear()


def composed_problem(**changes: str) -> dict:
    """
    数と文の列を持つ表から, 式で組み立てる問題を作る関数

    Parameters
    ----------
    **changes: str
        WRITTEN から変える答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    answers = {**WRITTEN, **changes}
    problem = new_problem("次の値")
    for key, value in (
        ("data.source", "/data/values.csv"), ("data.loader", "csv"),
        ("information.columns", ["x", "question", "memo", "answer"]),
        ("ml.use", True),
        ("ml.parts.0.keeps", ["model"]), ("ml.parts.0.role", "compose"),
        ("ml.parts.0.what", answers.pop("what")),
        *((f"ml.parts.0.compose.{name}", text)
          for name, text in answers.items())
    ):
        set_value(problem, key, value)

    return problem


def write_run(run_dir: Path, problem: dict) -> Path:
    """
    問題から書き出したままの式で学習した実験を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    problem: dict
        学習したときの問題の設定

    Returns
    ----------
    run_dir: Path
        問題の設定と config を残した実験のディレクトリ
    """
    save_problem(problem, run_dir)
    config = compose_config(read_composed(problem))
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"compose": config}, allow_unicode=True),
        encoding="utf-8"
    )

    return run_dir


@pytest.mark.parametrize("changes", [
    {"terms": "差: mse(予測, x)\n上限: 0.1 * mean(予測^2)"},
    {"terms": "差: mean(abs(予測 - x))\n上限: 0.5 * mean(予測^2)"},
    {"terms": WRITTEN["terms"] + "\n正: f(前) >= 0"},
    {"terms": "差: 1 * mse(予測, x)\n上限: 0.5 * mean(予測^2)"},
    {"names": WRITTEN["names"].replace("2 *", "3 *")},
    {"names": WRITTEN["names"].replace("幅 16", "幅 32")},
    {"names": WRITTEN["names"].replace("1 行前", "2 行前")},
    {"uses": "次の値 (x と並べる): 予測 + 1"},
    {"measures": WRITTEN["measures"].replace(
        "良い", "良い, 最良の時点を選ぶ"
    )}
])
def test_changed_formulas(tmp_path: Path, changes: dict[str, str]) -> None:
    """
    式か数かモデルの大きさを変えると変わったと言い切り, 元に戻すか, 変えた後の式
    で学習し直すと言わなくなることを確かめる関数 (重みを 1 と書くと, 重みの自動の
    調整が止まるので, 書いていないこととは違う)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    changes: dict[str, str]
        変える答え

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", composed_problem())
    changed = problem_parts(composed_problem(**changes))
    assert changed is not None
    assert changed_since(run, changed)

    assert not changed_since(run, problem_parts(composed_problem()))
    again = write_run(tmp_path / "again", composed_problem(**changes))
    assert not changed_since(again, changed)


@pytest.mark.parametrize(("names", "terms", "before", "after", "changed"), [
    ("t: 0..2\nu: モデル t -> 1", "差: mse(u(t), exp(-t))", "0..2", "0..3",
     True),
    ("費用 = [1, 2, 3]\nn: 求める 3, 0..1",
     "合計: sum(費用 * n)\n量: sum(n) >= 1", "3]", "4]", True),
    ("n: 求める 3, 0..1", "合計: sum(n)\n量: sum(n) >= 1", "0..1", "0..2",
     True),
    ("n: 求める [東, 西] x 3, 0..1", "合計: sum(n)\n量: sum(n) >= 1", "東",
     "北", False),
    ("n: 求める 3, 0..1, 試しながら探す 1000 回",
     "合計: sum(n)\n量: sum(n) >= 1", "1000", "2000", False),
    ("f: モデル 1 -> 1\ny: 3 回, 始め x, 次 y + f(y)", "差: mean(y^2)",
     "3 回", "4 回", True),
    ("G: モデル 2 -> 2\nD: モデル 2 -> 1, 固定\nz = normal(2)",
     "差: mean(D(G(z)))\n大きさ: mse(G(z), 0)", ", 固定", "", True),
    ("G: モデル 2 -> 2\nD: モデル 2 -> 1\nz = normal(2)",
     "作る (G だけ): -mean(D(G(z)))\n見分ける (D だけ): mean(D(G(z)))",
     " (G だけ)", "", True),
    ("qa: 文 question に続けて answer\npolicy: " + TUNED,
     "続き: ce(policy(qa, qa_mask), qa_labels)", "question", "memo", True),
    ("qa: 文 question に続けて answer\npolicy: " + TUNED,
     "続き: ce(policy(qa, qa_mask), qa_labels)", "LoRA 8", "LoRA 16", True)
])
def test_changed_lines(
    tmp_path: Path, names: str, terms: str, before: str, after: str,
    changed: bool
) -> None:
    """
    範囲, 使う数, 求める値, 繰り返しの回数, 学習しないモデル, 式ごとに動かすもの,
    言語モデルに渡す列を変えると変わったと言い切り, 行の名前と試す回数だけを変えて
    も言わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    before: str
        変える前の文
    after: str
        変えた後の文
    changed: bool
        変わったと言い切るか

    Returns
    ----------
    None
    """
    written = {"names": names, "terms": terms, "measures": "", "uses": ""}
    run = write_run(tmp_path / "run", composed_problem(**written))
    current = problem_parts(composed_problem(**{
        key: text.replace(before, after) for key, text in written.items()
    }))

    assert current is not None
    assert changed_since(run, current) is changed


@pytest.mark.parametrize("changes", [
    {"what": "説明を直した"},
    {"terms": "ずれの 2 乗: mse(予測, x)\n大きさ: 0.5 * mean(予測^2)"},
    {"terms": "差:  mse( 予測, x )\n上限: 0.5*mean(予測^2)"},
    {"measures": "比 (小さいほど良い): mean(abs(予測 - x)) / mean(abs(x))"},
    {"uses": "明日の値: 予測"}
])
def test_same_answers(tmp_path: Path, changes: dict[str, str]) -> None:
    """
    説明, 式の名前, 書き方, 確認に使う値, 横に並べる値だけを変えても, 変わったと
    言わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    changes: dict[str, str]
        変える答え

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", composed_problem())
    current = problem_parts(composed_problem(**changes))

    assert current is not None
    assert not changed_since(run, current)


def test_reordered_loops(tmp_path: Path) -> None:
    """
    回数が同じ繰り返しがいくつあっても, 行を並べ替えただけでは変わったと言わない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = ["a: 3 回, 始め x, 次 a + f(a)", "z: 3 回, 始め x, 次 z - f(z)",
             "m: 3 回 (別), 始め x, 次 m + 2 * f(m)"]
    written = {"terms": "差: mean(a^2) + mean(z^2) + mean(m^2)",
               "measures": "", "uses": ""}
    problems = [
        composed_problem(names="\n".join(["f: モデル 1 -> 1", *order]),
                         **written) for order in permutations(lines)
    ]
    run = write_run(tmp_path / "run", problems[0])

    for problem in problems:
        current = problem_parts(problem)
        assert current is not None and len(current["config"]["loops"]) == 2
        assert not changed_since(run, current)


def test_data_only_change(tmp_path: Path) -> None:
    """
    書いた文が同じなら, 入れたデータが変わっても, 式が変わったと言わないことを確
    かめる関数 (データの変化は, データセットの目印で見分ける)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    written = {"names": "途中 = 2 * v\nN: モデル 途中 -> 1",
               "terms": "差: mse(N(途中), 1)", "measures": "",
               "uses": "値: N(途中)"}
    wide = composed_problem(**written)
    narrow = composed_problem(**written)
    for problem, size in ((wide, 8), (narrow, 4)):
        for key, value in (
            ("data.loader", "array_folder"), ("data.source", "/data/arrays"),
            ("data.shapes", {"v": {"shape": [size]}})
        ):
            set_value(problem, key, value)
    run = write_run(tmp_path / "run", wide)
    before, after = problem_parts(wide), problem_parts(narrow)

    assert before is not None and after is not None
    assert before["shapes"] != after["shapes"]
    assert not changed_since(run, after)


@pytest.mark.parametrize("broken", ["problem.yaml", "config.yaml"])
@pytest.mark.parametrize("text", [None, "[", "- 1", "compose: 3", "\0"])
def test_uncertain_files(
    tmp_path: Path, broken: str, text: Optional[str]
) -> None:
    """
    実験に問題の設定か config が無いか読めなければ, 変わったと言わないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    broken: str
        読めなくするファイル
    text: Optional[str]
        ファイルの中身 (None なら消す)

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", composed_problem())
    current = problem_parts(composed_problem(terms="差: mean(abs(予測 - x))"))
    assert changed_since(run, current)
    if text is None:
        (run / broken).unlink()
    else:
        (run / broken).write_text(text, encoding="utf-8")

    assert not changed_since(run, current)


def test_rewritten_config(tmp_path: Path) -> None:
    """
    書き出した後に config の式を手で変えたか, 上書きして学習した実験は, 使った式を
    今の問題と比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", composed_problem())
    same = problem_parts(composed_problem())
    current = problem_parts(composed_problem(terms="差: mean(abs(予測 - x))"))
    place = run / "config.yaml"
    config = yaml.safe_load(place.read_text(encoding="utf-8"))

    config["trainer"] = {"epochs": 2}
    place.write_text(yaml.safe_dump(config, allow_unicode=True), "utf-8")
    assert changed_since(run, current)

    # 問題の式が変わっていなければ, 上書きして試した実験も古いと言わない
    config["compose"]["terms"]["差"]["formula"] = "mean(abs(予測 - y))"
    place.write_text(yaml.safe_dump(config, allow_unicode=True), "utf-8")
    assert not changed_since(run, same)
    assert changed_since(run, current)

    # 上書きして試した式を, 後から問題に書いたとき
    config["compose"] = compose_config(read_composed(
        composed_problem(terms="差: mean(abs(予測 - x))")
    ))
    place.write_text(yaml.safe_dump(config, allow_unicode=True), "utf-8")
    assert not changed_since(run, current)


@pytest.mark.parametrize(("names", "terms", "place", "value", "changes"), [
    ("f: モデル 1 -> 1\ny: 3 回, 始め x, 次 y + f(y)", "差: mean(y^2)",
     ("loops", "3 回", "steps"), 4, ("3 回", "4 回")),
    (WRITTEN["names"], WRITTEN["terms"], ("terms", "上限", "formula"),
     "mean(予測^4)", ("0.5 * mean(予測^2)", "mean(予測^4)"))
])
def test_tried_first(
    tmp_path: Path, names: str, terms: str, place: tuple[str, str, str],
    value: Any, changes: tuple[str, str]
) -> None:
    """
    config の上書きで先に試した式を問題に書いたとき, 試した実験を古いと言わない
    ことを確かめる関数 (回数から付く繰り返しの名前と, 累乗の書き方は違ってよい)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    place: tuple[str, str, str]
        上書きする, config の compose の中の場所
    value: Any
        上書きする値
    changes: tuple[str, str]
        問題の文の, 変える前と変えた後

    Returns
    ----------
    None
    """
    written = {"names": names, "terms": terms, "measures": "", "uses": ""}
    run = write_run(tmp_path / "run", composed_problem(**written))
    current = problem_parts(composed_problem(**{
        key: text.replace(*changes) for key, text in written.items()
    }))
    assert changed_since(run, current)

    config = yaml.safe_load((run / "config.yaml").read_text("utf-8"))
    part, name, key = place
    config["compose"][part][name][key] = value
    config["compose"]["terms"].get(name, {}).pop("weight", None)
    (run / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True), encoding="utf-8"
    )
    assert not changed_since(run, current)


def test_huge_weight(tmp_path: Path) -> None:
    """
    config の重みが小数にできない大きさでも, 止まらずに「変わっていない」と返すこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", composed_problem())
    place = run / "config.yaml"
    config = yaml.safe_load(place.read_text(encoding="utf-8"))
    config["compose"]["terms"]["差"]["weight"] = 10 ** 400
    place.write_text(yaml.safe_dump(config, allow_unicode=True), "utf-8")
    current = problem_parts(composed_problem(terms="差: mean(abs(予測 - x))"))

    assert not changed_since(run, current)


def test_problems_without_formulas(tmp_path: Path) -> None:
    """
    式で組み立てない問題, 式に直す所がある問題, 段を選んでいない問題では比べないこ
    とと, 段を取り出せば比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", composed_problem())
    template = composed_problem()
    set_value(template, "ml.parts.0.role", "predict")
    fault = composed_problem(terms="差: mse(予測, 無い名前)")
    changed = composed_problem(terms="差: mean(abs(予測 - x))")
    chained = add_part(changed, "次の段")
    for problem in (template, fault, chained, {"format_version": 99}):
        assert problem_parts(problem) is None
    assert not changed_since(run, None)

    # テンプレートで学習した実験は, 今の問題が式で組み立てるものでも比べない
    copied = write_run(tmp_path / "template", composed_problem())
    save_problem(template, copied)
    assert not changed_since(copied, problem_parts(changed))

    first = part_problem(chained, 0)
    assert changed_since(run, problem_parts(first))


def test_exported_project(tmp_path: Path) -> None:
    """
    実際に書き出した学習のプロジェクトの config と問題の設定のコピーでも比べられる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    written = {"names": "t: 0..2\nu: モデル t -> 1\nk = 0.00001",
               "terms": "差: mse(u(t), exp(-k * t))", "measures": "",
               "uses": "値: u(t)"}
    problem = composed_problem(**written)
    for key in ("data.source", "data.loader", "information.columns"):
        set_value(problem, key, None)
    make_project(problem, tmp_path / "project", accept_errors=True)
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(tmp_path / "project" / "problem.yaml", run)
    config = yaml.safe_load(
        (tmp_path / "project" / "configs" / "default" / "train.yaml")
        .read_text(encoding="utf-8")
    )
    (run / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True), encoding="utf-8"
    )

    assert not changed_since(run, problem_parts(problem))
    set_value(problem, "ml.parts.0.compose.names",
              written["names"].replace("0.00001", "0.00002"))
    assert changed_since(run, problem_parts(problem))


def test_same_copy_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ写しの実験が何件あっても, 写しの式を読むのは 1 回だけなことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    problem = composed_problem()
    runs = [write_run(tmp_path / name, problem) for name in "abc"]
    current = problem_parts(composed_problem(terms="差: mean(abs(予測 - x))"))
    reads: list[Any] = []
    monkeypatch.setattr(
        compose_changed, "read_composed",
        lambda copied: (reads.append(copied), read_composed(copied))[1]
    )

    assert all(changed_since(run, current) for run in [*runs, *runs])
    assert len(reads) == 1


@pytest.mark.parametrize("name", ["problem.yaml", "config.yaml"])
def test_large_files(tmp_path: Path, name: str) -> None:
    """
    大きい表を式の欄に書いて, 実験が残すファイルが 1 MiB を超えても, 式が変わった
    ことに気付くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        大きくするファイルの名前

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", composed_problem())
    with (run / name).open("a", encoding="utf-8") as file:
        file.write("# " + "0" * 2 * 1024 * 1024 + "\n")
    terms = WRITTEN["terms"].replace("0.5", "0.1")
    assert changed_since(run, problem_parts(composed_problem(terms=terms)))
    assert not changed_since(run, problem_parts(composed_problem()))
