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
import yaml

from ml_quest import example_problem, verdict_files
from ml_quest.problem import set_value
from ml_quest.verdict import (
    BAD_SHAPE, NOT_RECORDED, SILENT_ADVICE, UNREADABLE, Evaluation, verdict_of
)
from ml_quest.verdict_files import (
    MAX_COMPARE_FILES,
    MAX_EVALUATION_BYTES,
    evaluation_problem,
    note_silent_current,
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
        "検証用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、常に「no」を返すモデルでも "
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
        "全てのデータで数えた調整ランド指数 (ARI) の平均は 0.9 で、列の特徴を"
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


def saved_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    ML-Found の save_evaluation と同じく, 全ての行に全ての列を持たせる関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        表の行 (行ごとに列が違ってよい)

    Returns
    ----------
    saved: list[dict[str, Any]]
        最初に現れた順の列を全て持ち, 無い値は None の行
    """
    columns: list[str] = []
    for row in rows:
        columns += [column for column in row if column not in columns]
    saved = [{column: row.get(column) for column in columns}
             for row in rows]

    return saved


def metric_rows(
    metric: str, name: str, values: list[tuple[float, float, int]],
    extra: dict[str, Any]
) -> list[dict[str, Any]]:
    """
    選んだ指標で正解の列ごとに比べる行 (雛形が足す行) を作る関数

    Parameters
    ----------
    metric: str
        指標 (mae, rmse, loss, accuracy)
    name: str
        指標の画面の名前
    values: list[tuple[float, float, int]]
        (モデルの値, 相手の値, 行の数) の並び. 1 つが 1 つの相手
    extra: dict[str, Any]
        行に足す値 (分類の correct など)

    Returns
    ----------
    rows: list[dict[str, Any]]
        正解の列 × 比べる相手の行
    """
    rows = [
        {"metric": metric, "metric_name": name, "column": "temp_mean",
         "value": value, "trivial_value": trivial,
         "diff_mean": value - trivial, "diff_sd": 1.0, "rows": count,
         "trivial_name": f"相手 {index}", **extra}
        for index, (value, trivial, count) in enumerate(values)
    ]

    return rows


# 今の表の行と, 選んだ指標で比べる行. 回帰 (平均, 中央値, 今のやり方),
# 回帰で答えた今のやり方, 分類 (一番多い答え, 今のやり方), 分類で答えた
# 今のやり方, cross-entropy loss の分類, 正解の列が複数の回帰
METRIC_CASES = {
    "regression": (
        [{"rows": 547, "better_rows": 350, "worse_rows": 197,
          "trivial_answer": 15.2, "trivial_name": "常に平均値 (15.2) を返すモデル"},
         {"rows": 547, "better_rows": 300, "worse_rows": 247,
          "trivial_answer": 15.0,
          "trivial_name": "常に中央値 (15) を返すモデル"},
         {"rows": 540, "better_rows": 260, "worse_rows": 270,
          "trivial_answer": None, "trivial_name": "今のやり方 (前の日と同じ)"}],
        metric_rows("mae", "MAE", [(2.514, 7.812, 547), (2.514, 7.7, 547),
                                   (2.52, 2.442, 540)], {}),
    ),
    "reported_regression": (
        [{"rows": 40, "better_rows": 30, "worse_rows": 10,
          "trivial_answer": 3.0, "trivial_name": "常に平均値 (3) を返すモデル"},
         {"rows": 40, "error": 1.2, "trivial_error": 1.0,
          "error_name": "MAE", "trivial_name": "今のやり方"}],
        metric_rows("mae", "MAE", [(1.2, 2.0, 40)], {})
        + [{"metric": "mae", "metric_name": "MAE", "column": "y",
            "value": 1.2, "trivial_value": 1.0, "diff_mean": None,
            "diff_sd": None, "rows": 40, "trivial_name": "今のやり方"}],
    ),
    "classification": (
        [{"rows": 548, "correct": 477, "trivial_correct": 414,
          "trivial_answer": "no"},
         {"rows": 500, "correct": 430, "trivial_correct": 420,
          "trivial_answer": None, "trivial_name": "今のやり方 (天気予報)"}],
        metric_rows("accuracy", "accuracy",
                    [(477 / 548, 414 / 548, 548)], {"correct": 477})
        + metric_rows("accuracy", "accuracy",
                      [(430 / 500, 420 / 500, 500)], {"correct": 430}),
    ),
    "reported_classification": (
        [{"rows": 548, "correct": 477, "trivial_correct": 414,
          "trivial_answer": "no"},
         {"rows": 548, "correct": 477, "trivial_rate": 0.8,
          "trivial_answer": None, "trivial_name": "今のやり方"}],
        metric_rows("accuracy", "accuracy",
                    [(477 / 548, 414 / 548, 548), (477 / 548, 0.8, 548)],
                    {"correct": 477}),
    ),
    "loss": (
        [{"rows": 548, "correct": 477, "trivial_correct": 414,
          "trivial_answer": "no"}],
        metric_rows("loss", "cross-entropy loss", [(0.297, 0.562, 548)],
                    {"correct": 477}),
    ),
    "multi_regression": (
        [{"rows": 547, "better_rows": 350, "worse_rows": 197,
          "trivial_answer": "15.2, 70.1, 1013",
          "trivial_name": "常に列ごとの平均値 (15.2, 70.1, 1013) を返すモデル"},
         {"rows": 547, "better_rows": 351, "worse_rows": 196,
          "trivial_answer": None, "trivial_name": "今のやり方 (前の日と同じ)"}],
        metric_rows("mae", "MAE", [(2.514, 7.812, 547), (2.514, 2.442, 547),
                                   (9.474, 12.28, 547), (9.474, 12.18, 547),
                                   (4.865, 5.352, 547), (4.865, 6.26, 547)],
                    {}),
    ),
}


# 選んだ指標の行を足した表の判定 (accuracy は足す前と同じ判定)
METRIC_LEVELS = {
    "regression": "bad", "reported_regression": "bad",
    "classification": None, "reported_classification": None,
    "loss": "good", "multi_regression": "bad",
}


@pytest.mark.parametrize("case", sorted(METRIC_CASES))
def test_metric_rows_verdict(tmp_path: Path, case: str) -> None:
    """
    選んだ指標で正解の列ごとに比べる行を足した表を, ファイルから読んで
    列ごとに判定することを確かめる関数 (accuracy は足す前の判定のまま)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        METRIC_CASES の名前

    Returns
    ----------
    None
    """
    # 足す前の表と, 足した後の表 (save_evaluation と同じく全ての列を持つ)
    old, added = METRIC_CASES[case]
    before = tmp_path / "before"
    after = tmp_path / "after"
    write_evaluation(before, "trivial_test", saved_rows(old))
    write_evaluation(after, "trivial_test", saved_rows(old + added))
    expected = read_verdict(before)
    verdict = read_verdict(after)
    assert expected.level != "unknown"
    assert expected.columns == ()
    assert verdict.columns != ()

    # accuracy は判定の色, 文, 確率が足す前と同じで, 他は列ごとの判定
    level = METRIC_LEVELS[case]
    if level is None:
        assert verdict.to_dict() | {"columns": []} == expected.to_dict()
    else:
        assert verdict.level == level


@pytest.mark.parametrize(("name", "question", "note"), [
    ("3 日後も前の日と同じ", "この段の予測は、データの上の何と比べますか",
     "この判定は、学習用のデータから作った、常に同じ値を返すモデルとだけ"
     "比べています。問題の設定で答えた比べる相手「3 日後も前の日と同じ」とは"
     "比べていません。その相手とも比べるには、「この段の予測は、データの上の"
     "何と比べますか」に答えて学習し直してください。"),
    ("", "今のやり方をデータでどう書きますか",
     "この判定は、学習用のデータから作った、常に同じ値を返すモデルとだけ"
     "比べています。データの上の決まりで書いた相手とも比べるには、「今の"
     "やり方をデータでどう書きますか」に答えて学習し直してください。"),
    ("前の週の同じ曜日", "",
     "この判定は、学習用のデータから作った、常に同じ値を返すモデルとだけ"
     "比べています。問題の設定で答えた比べる相手「前の週の同じ曜日」とは"
     "比べていません。"),
])
def test_untested_note(
    tmp_path: Path, name: str, question: str, note: str
) -> None:
    """
    今のやり方と比べなかったことの評価 (current_untested) があれば, 判定の
    文に, 何と比べたかと, 問題の設定で答えた比べる相手とは比べていない
    ことが足されることを確認する関数 (名前が空なら名前の文を省き, 問いが空なら問いの
    文を省く)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        問題の設定で答えた比べる相手の名前
    question: str
        答えると比べられる問い
    note: str
        判定の文の後ろに足す文

    Returns
    ----------
    None
    """
    # 足す前の文
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_valid", [BAD_ROW], "valid")
    plain = read_verdict(run_dir).text
    assert plain is not None

    # 判定と同じ分割の評価なら足し, 見出しも何と比べたかの言い方にする
    untested = [{"name": name, "question": question, "reason": "理由"}]
    write_evaluation(run_dir, "current_untested", untested, "valid")
    assert read_verdict(run_dir).text == plain + note
    assert read_verdict(run_dir).title == (
        "常に同じ値を返すモデルを明らかに下回りました"
    )

    # 分割が違えば足さない
    write_evaluation(run_dir, "current_untested", untested, "test")
    assert read_verdict(run_dir).text == plain
    assert read_verdict(run_dir).title == "比べる相手を明らかに下回りました"


@pytest.mark.parametrize("row, level, title", [
    ({"rows": 120, "correct": 102, "trivial_correct": 90,
      "trivial_answer": "no"}, "good", "常に同じ値を返すモデルを上回りました"),
    ({"rows": 12, "correct": 8, "trivial_correct": 9,
      "trivial_answer": "no"}, "unclear",
     "常に同じ値を返すモデルと差があるとは言えません"),
])
def test_untested_title(
    tmp_path: Path, row: dict[str, Any], level: str, title: str
) -> None:
    """
    今のやり方と比べなかった実験の緑と黄の見出しが, 「比べる相手」でなく
    常に同じ値を返すモデルと比べたことを言い, 色は変えないことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    row: dict[str, Any]
        判定の表の 1 行
    level: str
        判定
    title: str
        見出し

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [row], "test")
    write_evaluation(run_dir, "current_untested", [
        {"name": "店長の勘", "question": "", "reason": "理由"}
    ], "test")
    verdict = read_verdict(run_dir)
    assert verdict.level == level
    assert verdict.title == title


@pytest.mark.parametrize("rows, title, compared", [
    # 種類 (trivial_kind) のある行: 常に同じ答えの相手はまとめて呼ぶ
    ([{"rows": 120, "correct": 102, "trivial_correct": 90,
       "trivial_answer": "no", "trivial_name": None,
       "trivial_kind": "constant"},
      {"rows": 120, "correct": 102, "trivial_correct": 60,
       "trivial_answer": None, "trivial_name": "頭 (backbone: a.pt)",
       "trivial_kind": "head"}],
     "常に同じ値を返すモデルと、既製の特徴の上に頭だけ学習したモデルを"
     "上回りました",
     "この判定は、常に同じ値を返すモデルと、既製の特徴の上に頭だけ学習した"
     "モデルとだけ比べています。"),
    # 3 つの種類で見出しが長すぎれば「<短い呼び方>など」
    ([{"rows": 120, "correct": 102, "trivial_correct": 90,
       "trivial_answer": "no", "trivial_name": None,
       "trivial_kind": "constant"},
      {"rows": 120, "correct": 102, "trivial_correct": 60,
       "trivial_answer": None, "trivial_name": "前", "trivial_kind": "before"},
      {"rows": 120, "correct": 102, "trivial_correct": 60,
       "trivial_answer": None, "trivial_name": "頭", "trivial_kind": "head"}],
     "微調整の前のモデルなどを上回りました",
     "この判定は、常に同じ値を返すモデルと、微調整の前のモデルと、既製の"
     "特徴の上に頭だけ学習したモデルとだけ比べています。"),
    # 種類の無い古い行: 名前が「常に」で始まらない相手は名前のまま
    ([{"rows": 120, "correct": 102, "trivial_correct": 90,
       "trivial_answer": "no", "trivial_name": None, "trivial_kind": None},
      {"rows": 120, "correct": 102, "trivial_correct": 60,
       "trivial_answer": None, "trivial_name": "手作りの規則",
       "trivial_kind": None}],
     "常に同じ値を返すモデルと、手作りの規則を上回りました",
     "この判定は、常に同じ値を返すモデルと、手作りの規則とだけ比べて"
     "います。"),
])
def test_untested_chosen_rivals(
    tmp_path: Path, rows: list[dict[str, Any]], title: str, compared: str
) -> None:
    """
    今のやり方と比べなかった実験で, 常に同じ値を返すモデルでない相手 (頭
    だけ学習したモデルなど) も判定の表にあれば, 見出しと文は相手の数を
    言わずに, 種類ごとの呼び方で比べた相手を言うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    rows: list[dict[str, Any]]
        判定の表の行
    title: str
        見出し
    compared: str
        何と比べたかの文

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", rows, "test")
    write_evaluation(run_dir, "current_untested", [
        {"name": "店長の勘", "question": "", "reason": "理由"}
    ], "test")
    verdict = read_verdict(run_dir)
    assert verdict.level == "good"
    assert verdict.title == title
    assert verdict.text is not None
    assert verdict.text.endswith(
        compared + "問題の設定で答えた比べる相手「店長の勘」とは比べて"
        "いません。"
    )


@pytest.mark.parametrize("head_correct, level, title", [
    # 頭だけ学習したモデル (28/30) に負け, 常に同じ答え (3/30) には勝つ
    (28, "bad", "既製の特徴の上に頭だけ学習したモデルを明らかに下回りました"),
    (21, "unclear",
     "既製の特徴の上に頭だけ学習したモデルと差があるとは言えません"),
    (10, "good",
     "常に同じ値を返すモデルと、既製の特徴の上に頭だけ学習したモデルを"
     "上回りました"),
])
def test_untested_chosen_title_by_level(
    tmp_path: Path, head_correct: int, level: str, title: str
) -> None:
    """
    緑の見出しは比べた相手を全て並べ, 赤と黄の見出しは色を決めた相手
    (最も手強い相手) だけを言い, 文は比べた相手を全て並べることを確認する
    関数 (モデルの accuracy は 20/30)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    head_correct: int
        頭だけ学習したモデルが当てた数
    level: str
        判定
    title: str
        見出し

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [
        {"rows": 30, "correct": 20, "trivial_correct": 3,
         "trivial_answer": "no", "trivial_name": None,
         "trivial_kind": "constant"},
        {"rows": 30, "correct": 20, "trivial_correct": head_correct,
         "trivial_answer": None, "trivial_name": "頭 (backbone: a.pt)",
         "trivial_kind": "head"},
    ], "test")
    write_evaluation(run_dir, "current_untested", [
        {"name": "", "question": "", "reason": "理由"}
    ], "test")
    verdict = read_verdict(run_dir)
    assert verdict.level == level
    assert verdict.title == title
    assert verdict.text is not None
    assert verdict.text.endswith(
        "この判定は、常に同じ値を返すモデルと、既製の特徴の上に頭だけ学習"
        "したモデルとだけ比べています。"
    )


def test_untested_chosen_title_by_metric(tmp_path: Path) -> None:
    """
    選んだ指標 (loss) の行で決めた赤の見出しも, 色を決めた相手だけを言う
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    base = {"rows": 100, "metric": "loss", "metric_name": "cross-entropy",
            "column": "y", "value": 0.5, "diff_sd": 0.2}
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [
        {**base, "trivial_name": "常に学習用の割合を返すモデル",
         "trivial_kind": "constant", "trivial_value": 0.7, "diff_mean": -0.2},
        {**base, "trivial_name": "頭", "trivial_kind": "head",
         "trivial_value": 0.3, "diff_mean": 0.2},
    ], "test")
    write_evaluation(run_dir, "current_untested", [
        {"name": "", "question": "", "reason": "理由"}
    ], "test")
    verdict = read_verdict(run_dir)
    assert verdict.level == "bad"
    assert verdict.title == (
        "既製の特徴の上に頭だけ学習したモデルを明らかに下回りました"
    )


def test_untested_chosen_needs_deciding_row(tmp_path: Path) -> None:
    """
    accuracy の判定で, 指標のある行にだけある相手 (色を決めなかった相手)
    は, 見出しと文に並べないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [
        {"rows": 120, "correct": 102, "trivial_correct": 90,
         "trivial_answer": "no", "trivial_name": None,
         "trivial_kind": "constant", "metric": None, "column": None,
         "value": None, "trivial_value": None, "diff_mean": None,
         "diff_sd": None},
        {"rows": 120, "correct": 102, "trivial_correct": None,
         "trivial_answer": None, "trivial_name": "頭", "trivial_kind": "head",
         "metric": "accuracy", "column": "y", "value": 0.85,
         "trivial_value": 0.5, "diff_mean": 0.35, "diff_sd": 0.5},
    ], "test")
    write_evaluation(run_dir, "current_untested", [
        {"name": "", "question": "", "reason": "理由"}
    ], "test")
    verdict = read_verdict(run_dir)
    assert verdict.title == "常に同じ値を返すモデルを上回りました"


def test_untested_alone(tmp_path: Path) -> None:
    """
    今のやり方と比べなかったことの評価だけの実験は, 判定の表が無いので
    差の表を探し, 無ければ記録していないとすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "current_untested",
                     [{"name": "a", "question": "", "reason": "b"}])
    assert read_verdict(run_dir).reason == NOT_RECORDED


# 前の学習のスクリプトが書いた, 常に同じ値を返すモデルとだけ比べた判定の表の
# 行 (順に緑, 黄, 赤) と, 種類を書いていない行, 今のやり方と比べた行
CONSTANT_ROWS = {
    level: [{"rows": 120, "better_rows": better, "worse_rows": 120 - better,
             "trivial_answer": 7.5, "trivial_kind": "constant",
             "trivial_name": "常に平均値 (7.5) を返すモデル"}]
    for level, better in (("good", 100), ("unclear", 61), ("bad", 20))
}
OLD_ROWS = [{key: value for key, value in CONSTANT_ROWS["good"][0].items()
             if key != "trivial_kind"}]
CURRENT_ROW = {"rows": 120, "better_rows": 90, "worse_rows": 30,
               "trivial_answer": None, "trivial_kind": "current",
               "trivial_name": "今のやり方 (計画の値)"}

# 損の差の表の, いつも同じ行動をとる場合とだけ比べた行
DECISION_ROWS = [{
    "rows": 120, "value": 95.0, "trivial_value": 455.0, "diff_mean": -3.0,
    "diff_sd": 4.0, "better": "lower", "trivial_answer": 9.0,
    "trivial_name": "常に学習用データの 75% 分位点 (9) を答える場合",
    "trivial_kind": "constant",
}]


def current_problem(
    changes: tuple[tuple[str, Any], ...] = (),
    current: Any = ("column", "planned"), source: Any = "data/data.csv"
) -> dict[str, Any]:
    """
    今のやり方をデータの上の決まりで答えた, 列を予測する問題の設定を作る関数

    Parameters
    ----------
    changes: tuple[tuple[str, Any], ...] = ()
        答えを変える問いと値
    current: Any = ("column", "planned")
        今のやり方の種類と値 (None なら文だけで答えた問題)
    source: Any = "data/data.csv"
        データの場所 (None ならデータを入れていない)

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定
    """
    problem = example_problem("解約の引き止め")
    for key, value in (
        ("ml.parts.0.task", "regression"), ("ml.parts.0.output", "value"),
        ("ml.parts.0.target.column", "amount"),
        ("ml.parts.0.evaluation.metric", "mae"),
        ("ml.parts.0.baseline", "計画の値"), *changes,
    ):
        set_value(problem, key, value)
    set_value(problem, "action.decision",
              {"type": "quantity", "under_cost": 3, "over_cost": 1})
    if current is not None:
        field = "column" if current[0] == "column" else "periods"
        set_value(problem, "action.current",
                  {"type": current[0], field: current[1]})
    set_value(problem, "data.source", source)

    return problem


def write_run(
    run_dir: Path, tables: dict[str, list[dict[str, Any]]],
    problem: Any = None
) -> Path:
    """
    評価と問題の設定のコピーのある実験のディレクトリを作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    tables: dict[str, list[dict[str, Any]]]
        評価の名前から行 (分割は名前の末尾. 分割の無い名前は test)
    problem: Any = None
        問題の設定 (文字ならそのまま書き, None なら書かない)

    Returns
    ----------
    run_dir: Path
        実験のディレクトリ
    """
    for name, rows in tables.items():
        split = "valid" if name.endswith("valid") else "test"
        write_evaluation(run_dir, name, saved_rows(rows), split)
    if problem is not None:
        text = problem if isinstance(problem, str) else yaml.safe_dump(
            problem, allow_unicode=True
        )
        (run_dir / "problem.yaml").write_text(text, encoding="utf-8")

    return run_dir


@pytest.mark.parametrize(("tables", "before", "after"), [
    ({"trivial_test": CONSTANT_ROWS["good"]}, "good", "unclear"),
    ({"trivial_test": CONSTANT_ROWS["unclear"]}, "unclear", "unclear"),
    ({"trivial_test": CONSTANT_ROWS["bad"]}, "bad", "bad"),
    ({"trivial_test": OLD_ROWS}, "good", "unclear"),
    ({"trivial_valid": CONSTANT_ROWS["good"]}, "good", "unclear"),
    ({"trivial_test": CONSTANT_ROWS["good"],
      "decision_test": DECISION_ROWS}, "good", "unclear"),
    ({"decision_test": DECISION_ROWS}, "good", "unclear"),
    ({"trivial_test": CONSTANT_ROWS["good"],
      "baseline_valid": [{"rows": 9}]}, "good", "unclear"),
    ({"trivial_test": CONSTANT_ROWS["good"] + [
        {**CURRENT_ROW, "trivial_kind": "head",
         "trivial_name": "頭だけ学習したモデル"}]}, "good", "unclear"),
])
def test_silent_current(
    tmp_path: Path, tables: dict[str, list[dict[str, Any]]], before: str,
    after: str
) -> None:
    """
    今のやり方を答えたのに比べたかどうかの記録が無い実験は, 比べていない
    ことと比べ方を文に出し, 残りの相手を上回っていても緑にしないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    tables: dict[str, list[dict[str, Any]]]
        評価の名前から行
    before: str
        問題の設定のコピーが無いときの判定
    after: str
        今のやり方を答えた問題の設定のコピーがあるときの判定

    Returns
    ----------
    None
    """
    plain = read_verdict(write_run(tmp_path / "plain", tables))
    run_dir = write_run(tmp_path / "run", tables, current_problem())
    verdict = read_verdict(run_dir)
    assert (plain.level, verdict.level) == (before, after)
    assert "今のやり方" not in plain.text

    # 文は, 答えた相手の名前, 比べ方, (黄に変えたときの) 訳の順
    assert verdict.text.startswith(plain.text)
    note = f"問題の設定で答えた比べる相手「計画の値」とは比べていません。{SILENT_ADVICE}"
    assert note in verdict.text
    changed = verdict.text.endswith(
        "比べるまでは、今のやり方より良いとは言えません。"
    )
    assert changed == (before == "good")
    if before != "good":
        assert verdict.title.startswith("常に同じ値を返すモデル")

    # 損の差の表で判定しても, 指標の判定に同じことを書く
    if verdict.metric_verdict is not None:
        assert note in verdict.metric_verdict.text


def test_silent_current_without_name(tmp_path: Path) -> None:
    """
    比べる相手の名前を答えていない問題では, 「今のやり方」と呼ぶことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = current_problem((("ml.parts.0.baseline", None),))
    run_dir = write_run(
        tmp_path, {"trivial_test": CONSTANT_ROWS["good"]}, problem
    )
    assert f"今のやり方とは比べていません。{SILENT_ADVICE}" in (
        read_verdict(run_dir).text
    )


# 判定を変えない実験の, 評価の名前から行と, 問題の設定
FORECAST = (("ml.parts.0.task", "forecasting"),)
UNCHANGED = {
    "今のやり方と比べた": (
        {"trivial_test": CONSTANT_ROWS["good"] + [CURRENT_ROW]},
        current_problem()),
    "種類の無い行で比べた": (
        {"trivial_test": OLD_ROWS + [
            {**CURRENT_ROW, "trivial_kind": None}]}, current_problem()),
    "名前だけの行で比べた": (
        {"trivial_test": OLD_ROWS + [
            {**CURRENT_ROW, "trivial_kind": None,
             "trivial_name": "計画の値"}]}, current_problem()),
    "損の差の表だけで比べた": (
        {"trivial_test": CONSTANT_ROWS["good"], "decision_test": [
            *DECISION_ROWS, {**DECISION_ROWS[0], "trivial_kind": "current",
                             "trivial_name": "今のやり方 (計画の値)"}]},
        current_problem()),
    "判定の表だけで比べた": (
        {"trivial_test": CONSTANT_ROWS["good"] + [CURRENT_ROW],
         "decision_test": DECISION_ROWS}, current_problem()),
    "別の表で比べた": (
        {"trivial_test": CONSTANT_ROWS["good"],
         "baseline_test": [{"rows": 120}]}, current_problem()),
    "比べなかった記録がある": (
        {"trivial_test": CONSTANT_ROWS["good"], "current_untested": [
            {"name": "計画の値", "question": "", "reason": "理由。"}]},
        current_problem()),
    "文だけで答えた": (
        {"trivial_test": CONSTANT_ROWS["good"]},
        current_problem(current=None)),
    "データを入れていない": (
        {"trivial_test": CONSTANT_ROWS["good"]},
        current_problem(source=None)),
    "正解の列が複数で値が 1 列": (
        {"trivial_test": CONSTANT_ROWS["good"]},
        current_problem((("ml.parts.0.target.extra", ["fee"]),))),
    "時刻の間隔が分からない": (
        {"trivial_test": CONSTANT_ROWS["good"]},
        current_problem(FORECAST, current=("lag", 7))),
    "差の表で判定した": (
        {"other_test": [{"mae": 1.0, "mae_diff": -0.5}]}, current_problem()),
    "問題の設定が無い": ({"trivial_test": CONSTANT_ROWS["good"]}, None),
    "問題の設定を読めない": (
        {"trivial_test": CONSTANT_ROWS["good"]}, "- ["),
    "問題の設定の形が違う": (
        {"trivial_test": CONSTANT_ROWS["good"]},
        "format_version: 3\nml: 5\naction: [1]\n"),
    "役割の答えの形が違う": (
        {"trivial_test": CONSTANT_ROWS["good"]},
        current_problem((("ml.parts.0.role", [1]),))),
}


@pytest.mark.parametrize("case", list(UNCHANGED))
def test_silent_current_unchanged(tmp_path: Path, case: str) -> None:
    """
    今のやり方と比べた実験, 比べなかった記録のある実験, 比べる値の無い
    問題の実験では, 判定が問題の設定に左右されないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        UNCHANGED の名前

    Returns
    ----------
    None
    """
    tables, problem = UNCHANGED[case]
    plain = read_verdict(write_run(tmp_path / "plain", tables))
    verdict = read_verdict(write_run(tmp_path / "run", tables, problem))
    assert verdict == plain
    assert SILENT_ADVICE not in (verdict.text or "")


def test_broken_untested_is_recorded(tmp_path: Path) -> None:
    """
    比べなかった記録のファイルが壊れていて読めないときは, 記録が無いものと
    して扱わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = write_run(tmp_path, {"trivial_test": CONSTANT_ROWS["good"]},
                        current_problem())
    (run_dir / "evaluations" / "current_untested.json").write_text("{")
    assert read_verdict(run_dir).level == "good"


def test_note_silent_current_from_evaluations() -> None:
    """
    評価を自分で読んだ側が渡しても, read_verdict と同じ決まりで記録を足し,
    元の並びを変えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    table = Evaluation(
        name="trivial_test", split="test", kind="table",
        rows=CONSTANT_ROWS["good"], total_rows=1
    )
    other = Evaluation(
        name="baseline_test", split="test", kind="table",
        rows=[{"rows": 120}], total_rows=1
    )
    given = [table]
    noted = note_silent_current(given, current_problem())
    assert verdict_of(noted).level == "unclear"
    assert given == [table]
    assert note_silent_current([table, other], current_problem()) == [
        table, other
    ]
    assert note_silent_current(given, None) == given
