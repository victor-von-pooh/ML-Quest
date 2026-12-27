"""
CI の学習のテストの分け方が, 全てのファイルを 1 回ずつ回すことを確認するテスト
"""
from pathlib import Path
import runpy

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SHARD = runpy.run_path(str(ROOT / ".github" / "shard.py"))["shard_files"]


def train_job() -> dict:
    """
    CI の学習のテストのジョブの設定を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    job: dict
        ci.yml の train のジョブ
    """
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    job = yaml.safe_load(text)["jobs"]["train"]

    return job


def test_every_file_runs_once() -> None:
    """
    CI のジョブの数で分けると, どのテストのファイルもちょうど 1 つのジョブに入る
    """
    count = len(train_job()["strategy"]["matrix"]["shard"])
    given = [name for index in range(count) for name in SHARD(index, count)]
    every = [path.relative_to(ROOT).as_posix()
             for path in (ROOT / "tests").rglob("*.py")
             if path.name.startswith("test_") or path.stem.endswith("_test")]
    assert sorted(given) == sorted(every)


def test_job_passes_its_own_number() -> None:
    """
    ジョブの番号と数は matrix から渡す (数を 2 か所に書くと, 片方だけを変えて回
    らないファイルができる)
    """
    runs = "\n".join(step.get("run", "") for step in train_job()["steps"])
    assert ("python .github/shard.py ${{ strategy.job-index }} "
            "${{ strategy.job-total }}") in runs


def test_new_file_joins_a_job(tmp_path: Path) -> None:
    """
    足したファイルは, 深い場所にあってもどれかのジョブに入る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = ["tests/test_a.py", "tests/test_b.py", "tests/more/c_test.py"]
    for name in [*names, "tests/helper.py"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    given = [name for index in range(2)
             for name in SHARD(index, 2, tmp_path)]
    assert sorted(given) == sorted(names)


@pytest.mark.parametrize(("index", "count"), [(2, 2), (-1, 2), (1, 2)])
def test_refuse_empty_job(tmp_path: Path, index: int, count: int) -> None:
    """
    番号が合わないジョブと, 回すファイルの無いジョブは失敗にする

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    index: int
        ジョブの番号
    count: int
        ジョブの数

    Returns
    ----------
    None
    """
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").touch()
    with pytest.raises(ValueError):
        SHARD(index, count, tmp_path)
