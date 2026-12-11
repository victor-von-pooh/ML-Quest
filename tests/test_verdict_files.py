"""
評価のファイルから判定を読むテスト. 判定の計算と文のテストは
tests/test_verdict.py にある (ML-Dashboard と ML-Provide はこの読み方を呼ぶ)
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from ml_quest import verdict_files
from ml_quest.verdict import BAD_SHAPE, NOT_RECORDED, UNREADABLE
from ml_quest.verdict_files import (
    MAX_COMPARE_FILES,
    MAX_EVALUATION_BYTES,
    evaluation_problem,
    read_plain_file,
    read_verdict,
)


@pytest.fixture(autouse=True)
def clear_compare_cache() -> None:
    """
    テストごとに差の表のキャッシュを空にする関数 (前のテストの結果を使わない
    ため)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    verdict_files.COMPARE_CACHE.clear()


def write_evaluation(
    run_dir: Path, name: str, rows: list[dict[str, Any]],
    split: str = "test"
) -> Path:
    """
    ML-Found の約束の形の評価のファイルを書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        評価の名前
    rows: list[dict[str, Any]]
        表の行
    split: str = "test"
        分割

    Returns
    ----------
    path: Path
        書いたファイル
    """
    path = run_dir / "evaluations" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "name": name, "split": split, "kind": "table", "x": None,
        "columns": list(rows[0]) if rows else [], "rows": rows,
        "description": None, "baseline": "いつも一番多い答え",
        "guard": False, "epoch": 2,
        "created_at": "2026-11-08T22:00:03+09:00"
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    return path


# 赤の分類の数 (12 行で 5 回, いつも no で 9 回)
BAD_ROW = {"rows": 12, "correct": 5, "trivial_correct": 9,
           "trivial_answer": "no"}


def test_read_verdict(tmp_path: Path) -> None:
    """
    実験のディレクトリの評価のファイルから判定を読むことと, テスト用を先に
    使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 評価の無い実験は記録していない
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert read_verdict(run_dir).reason == NOT_RECORDED

    # 検証用だけでも判定し, テスト用があればテスト用
    write_evaluation(run_dir, "trivial_valid", [BAD_ROW], "valid")
    verdict = read_verdict(run_dir)
    assert verdict.level == "bad" and verdict.split == "valid"
    assert verdict.text == (
        "検証用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、いつも「no」と答えるだけで "
        "75.0% 当たります。"
    )
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 120, "correct": 102, "trivial_correct": 90}]
    )
    verdict = read_verdict(run_dir)
    assert verdict.level == "good" and verdict.split == "test"
    assert verdict.to_dict()["p_value"] == verdict.p_value


@pytest.mark.parametrize("content", [
    "{",
    "[1, 2]",
    '{"name": "trivial_valid", "rows": 1}',
    "[" * 100_000 + "]" * 100_000,
    '{"name": "trivial_valid", "columns": [], "rows": ['
    + "[" * 100_000 + "]" * 100_000 + "]}",
])
def test_bad_file_is_skipped(tmp_path: Path, content: str) -> None:
    """
    悪いファイル (壊れた JSON, 辞書でない, 形の違う, 深すぎる入れ子) だけを
    飛ばし, 残りのファイルで判定することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    content: str
        壊れた検証用のファイルの中身

    Returns
    ----------
    None
    """
    # 検証用が壊れていても, テスト用が赤なら赤と判定する
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    valid = run_dir / "evaluations" / "trivial_valid.json"
    valid.write_text(content, encoding="utf-8")
    assert read_verdict(run_dir).level == "bad"

    # 悪いファイルだけなら記録していないものと同じ
    (run_dir / "evaluations" / "trivial_test.json").unlink()
    assert read_verdict(run_dir).reason == NOT_RECORDED


def test_bad_test_falls_back_to_valid(tmp_path: Path) -> None:
    """
    テスト用のファイルが悪ければ, 検証用で判定することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_valid", [BAD_ROW], "valid")
    test = run_dir / "evaluations" / "trivial_test.json"

    # 壊れたファイルと大きすぎるファイル
    test.write_text("{", encoding="utf-8")
    assert read_verdict(run_dir).split == "valid"
    test.write_bytes(b" " * (MAX_EVALUATION_BYTES + 1))
    assert read_verdict(run_dir).split == "valid"

    # 中の name がファイルの名前と違うファイル
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    data = json.loads(test.read_text(encoding="utf-8"))
    test.write_text(
        json.dumps({**data, "name": "other"}), encoding="utf-8"
    )
    assert read_verdict(run_dir).split == "valid"

    # 列の無いファイル
    test.write_text(
        json.dumps({**data, "columns": None}), encoding="utf-8"
    )
    assert read_verdict(run_dir).split == "valid"


def test_columns_and_curve(tmp_path: Path) -> None:
    """
    行を列だけに絞ることと, 横軸の列のある曲線は形の違いとすることを
    確かめる関数 

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    test = write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    data = json.loads(test.read_text(encoding="utf-8"))

    # 列に無い correct は数えない (分類でも回帰でもなく形の違い)
    columns = ["rows", "trivial_correct", "trivial_answer"]
    test.write_text(
        json.dumps({**data, "columns": columns}), encoding="utf-8"
    )
    assert read_verdict(run_dir).reason == BAD_SHAPE

    # 横軸の列のある曲線は表でないので形の違い, 横軸の無い曲線は表
    test.write_text(
        json.dumps({**data, "kind": "curve", "x": "rows"}), encoding="utf-8"
    )
    assert read_verdict(run_dir).reason == BAD_SHAPE
    test.write_text(
        json.dumps({**data, "kind": "curve", "x": "none"}), encoding="utf-8"
    )
    assert read_verdict(run_dir).level == "bad"


@pytest.mark.skipif(os.name == "nt", reason="リンクを作れない環境がある")
def test_read_verdict_links(tmp_path: Path) -> None:
    """
    リンクの評価のファイルと評価の保存場所をたどらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 外の評価を指すファイルのリンクは飛ばす
    outside = write_evaluation(tmp_path / "outside", "trivial_test", [BAD_ROW])
    run_dir = tmp_path / "run"
    (run_dir / "evaluations").mkdir(parents=True)
    (run_dir / "evaluations" / "trivial_test.json").symlink_to(outside)
    assert read_verdict(run_dir).reason == NOT_RECORDED

    # 評価の保存場所がリンクなら記録していないものと同じ
    shutil.rmtree(run_dir / "evaluations")
    (run_dir / "evaluations").symlink_to(outside.parent)
    assert read_verdict(run_dir).reason == NOT_RECORDED


def test_unexpected_error_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読む途中の予期しないエラー (RecursionError など) を判定できないにする
    ことを確かめる関数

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
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])

    def deep(*_: Any) -> None:
        raise RecursionError

    monkeypatch.setattr(verdict_files, "load_evaluations", deep)
    assert read_verdict(run_dir).reason == UNREADABLE


NO_FIFO = pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason="FIFO を作れない環境"
)


@NO_FIFO
@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_read_plain_file(tmp_path: Path, use_dir_fd: bool) -> None:
    """
    評価のファイルを開くときに, リンク, FIFO, 上限を超えるファイルを
    読まないことを, dir_fd を使う場合と使わない場合で確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    use_dir_fd: bool
        dir_fd を使うか

    Returns
    ----------
    None
    """
    (tmp_path / "plain.json").write_bytes(b"12345")
    (tmp_path / "link.json").symlink_to(tmp_path / "plain.json")
    os.mkfifo(tmp_path / "fifo.json")
    dir_fd = (
        os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
        if use_dir_fd else None
    )
    try:
        plain = tmp_path / "plain.json"
        assert read_plain_file(plain, dir_fd, 5) == b"12345"
        # 上限 + 1 バイトまでで止め, 超えれば読まない
        assert read_plain_file(plain, dir_fd, 4) is None
        assert read_plain_file(tmp_path / "link.json", dir_fd, 5) is None
        # FIFO は書く側を待たずに, 普通のファイルでないとして読まない
        assert read_plain_file(tmp_path / "fifo.json", dir_fd, 5) is None
        assert read_plain_file(tmp_path / "missing.json", dir_fd, 5) is None
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


def test_read_plain_file_swapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    dir_fd を使わない場合に, 確かめた後に別のファイルに替わると読まない
    ことを確かめる関数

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
    (tmp_path / "plain.json").write_bytes(b"12345")
    (tmp_path / "other.json").write_bytes(b"secret")
    # 開くときだけ別のファイル (確かめた後に置き換えられた場合)
    real_open = os.open

    def swapped(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        """
        渡されたパスの代わりに other.json を開く関数

        Parameters
        ----------
        path: Any
            渡されたパス (使わない)
        flags: int
            開く旗
        *args: Any
            os.open の残りの引数
        **kwargs: Any
            os.open の名前付きの引数

        Returns
        ----------
        fd: int
            開いたファイル
        """
        return real_open(tmp_path / "other.json", flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swapped)
    assert read_plain_file(tmp_path / "plain.json", None, 100) is None


def test_read_verdict_without_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    dir_fd を使えない環境 (Windows など) でも普通のファイルを読み,
    読む前に evaluations/ がリンクに替わると読まないことを確かめる関数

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
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    monkeypatch.setattr(os, "supports_dir_fd", set())
    assert read_verdict(run_dir).level == "bad"

    # 集めた後に evaluations/ を外を指すリンクに置き換えると読まない
    folder = run_dir / "evaluations"
    files = verdict_files.verdict_file_paths(folder)
    outside = write_evaluation(tmp_path / "outside", "trivial_test", [BAD_ROW])
    shutil.rmtree(folder)
    folder.symlink_to(outside.parent)
    assert verdict_files.load_evaluations(folder, files) == []
    monkeypatch.undo()
    assert verdict_files.load_evaluations(folder, files) == []


def test_evaluation_problem(tmp_path: Path) -> None:
    """
    評価のファイルの形と名前の問題の理由を分け, 大文字と小文字だけが違う
    同じファイルは同じ名前とみなすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = {"name": "metrics", "columns": [], "rows": []}
    assert evaluation_problem(None, "metrics", data) is None
    assert evaluation_problem(None, "other", data) == (
        "中の name がファイルの名前と違います"
    )
    assert evaluation_problem(None, "metrics", {"name": "x"}) == (
        "形が違います"
    )
    assert evaluation_problem(None, "metrics", {**data, "rows": [1]}) == (
        "形が違います"
    )
    # 末尾の改行や : を含む名前は決まりに合わない
    for name in ("metrics\n", "bad:name"):
        assert evaluation_problem(None, name, {**data, "name": name}) == (
            "名前が決まりに合っていません"
        )

    # 大文字と小文字を区別しない保存場所で name="Metrics" で書き直した場合
    # (区別する保存場所では, 同じファイルを指すハードリンクで作る)
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "metrics", [BAD_ROW])
    folder = run_dir / "evaluations"
    upper = {**data, "name": "Metrics"}
    if not (folder / "Metrics.json").exists():
        os.link(folder / "metrics.json", folder / "Metrics.json")
    assert evaluation_problem(folder, "metrics", upper) is None

    # 別のファイルなら, 大文字と小文字だけの違いでも同じとみなさない
    # (2 つのファイルを置ける, 大文字と小文字を区別する保存場所だけ)
    other = tmp_path / "other"
    write_evaluation(other, "metrics", [BAD_ROW])
    other_folder = other / "evaluations"
    if not (other_folder / "Metrics.json").exists():
        (other_folder / "Metrics.json").write_text("{}", encoding="utf-8")
        assert evaluation_problem(other_folder, "metrics", upper) == (
            "中の name がファイルの名前と違います"
        )


def test_skipped_names_and_order(tmp_path: Path) -> None:
    """
    一時ファイル (. で始まる) と, 判定に使う名前のディレクトリを飛ばし,
    名前の順に読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_valid", [BAD_ROW], "valid")
    folder = run_dir / "evaluations"

    # 一時ファイルは, 中身が正しくても読まない
    temp = write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    temp.rename(folder / ".trivial_test.json")
    assert read_verdict(run_dir).split == "valid"

    # 判定に使う名前のディレクトリは読まない
    (folder / "trivial_test.json").mkdir()
    assert read_verdict(run_dir).split == "valid"
    assert [
        path.name for path in verdict_files.verdict_file_paths(folder)
    ] == ["trivial_valid.json"]

    # 名前の順 (大文字と小文字だけが違うファイルも並びが決まる)
    (folder / "trivial_test.json").rmdir()
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    paths = verdict_files.verdict_file_paths(folder)
    assert [path.name for path in paths] == sorted(
        path.name for path in paths
    ) == ["trivial_test.json", "trivial_valid.json"]


def test_read_verdict_from_diff_table(tmp_path: Path) -> None:
    """
    trivial_<分割> の評価が無い実験は, 比べる相手との差の表を読んで判定し,
    大きいファイルは読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    path = write_evaluation(run_dir, "group_stability", [{
        "ari": 0.9, "ari_baseline": 0.8, "ari_diff": 0.1
    }], "all")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["baseline"] = "列の特徴をそのまま k-means で分けたグループ"
    data["better"] = {"ari": "higher", "other": "higher", "ari_diff": "up"}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    verdict = read_verdict(run_dir)
    assert verdict.level == "good" and verdict.split == "all"
    assert verdict.text == (
        "全てのデータで数えたグループの一致 (調整ランド指数) は 0.9 で、列の特徴を"
        "そのまま k-means で分けたグループ (0.8) より良い値でした。"
    )

    # 説明の長い 1 行の表も, 評価のタブと同じ上限までは読む
    data["description"] = "x" * (1024 * 1024)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert read_verdict(run_dir).level == "good"

    # 上限を超える大きさのファイルは読まない
    data["description"] = "x" * MAX_EVALUATION_BYTES
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert read_verdict(run_dir).reason == NOT_RECORDED


def test_compare_files_cached_and_limited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    差の表を探すときは, 変わっていないファイルを読み直さず, 名前の順に
    先頭の MAX_COMPARE_FILES 個だけを見ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        読んだ回数を数えるため

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    path = write_evaluation(run_dir, "group_stability", [{
        "ari": 0.9, "ari_baseline": 0.8, "ari_diff": 0.1
    }], "all")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["better"] = {"ari_diff": "higher"}
    path.write_text(json.dumps(data), encoding="utf-8")
    calls: list[str] = []
    original = verdict_files.load_evaluations

    def counted(folder: Path, files: list[Path], *args: Any,
                **kwargs: Any) -> Any:
        calls.extend(file.name for file in files)
        return original(folder, files, *args, **kwargs)

    monkeypatch.setattr(verdict_files, "load_evaluations", counted)

    # 2 回目は読み直さない. 書き換えると読み直す
    assert read_verdict(run_dir).level == "good"
    assert read_verdict(run_dir).level == "good"
    assert calls == ["group_stability.json"]
    data["rows"][0]["ari_diff"] = -0.1
    data["rows"][0]["ari"] = 0.7
    path.write_text(json.dumps(data) + " " * 8, encoding="utf-8")
    assert read_verdict(run_dir).level == "bad"
    assert calls == ["group_stability.json"] * 2

    # 同じ大きさで書き換え, 更新の時刻 (mtime) を戻しても読み直す (ctime)
    before = path.stat()
    old = path.read_text(encoding="utf-8")
    data["rows"][0]["ari_diff"] = 0.1
    data["rows"][0]["ari"] = 0.9
    new = json.dumps(data)
    path.write_text(new + " " * (len(old) - len(new)), encoding="utf-8")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    assert read_verdict(run_dir).level == "good"
    assert calls == ["group_stability.json"] * 3

    # 名前の順で先頭の MAX_COMPARE_FILES 個より後ろの差の表は見ない
    for index in range(MAX_COMPARE_FILES):
        write_evaluation(run_dir, f"a{index:03d}", [{"x": 1}], "all")
    calls.clear()
    assert read_verdict(run_dir).reason == NOT_RECORDED
    assert "group_stability.json" not in calls
