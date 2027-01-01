"""
式で組み立てる課題の学習のコードが, 画像と組にした配列を全てメモリに読み込まず
に, 使う件だけをファイルから読むことを確認するテスト
"""

from pathlib import Path
from typing import Any

import pytest

from composed import composed
from ml_quest import make_project
from shared import export_dataset
from test_assembly import load_script
from test_compose_training import write_images, write_scene


@pytest.mark.parametrize(("name", "names"), [
    ("halves", {"image"}), ("scene", {"image", "poses"})
])
def test_arrays_stay_in_files(
    name: str, names: set, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像と組にした配列はファイルに置いたまま開き, 値は同じで, 学習の中で書き替
    えてもデータセットは変わらない
    """
    for module in ("torch", "ml_eda", "ml_found.compose", "ml_modelcontrol"):
        pytest.importorskip(module)
    writer = write_images if name == "halves" else write_scene
    problem = composed(name, writer(tmp_path), tmp_path / "copies")
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    script = load_script(project, f"mapped_{name}")
    cfg, _ = script.load_project_config(str(project), [])

    # 開いたファイルと開き方の記録
    opened: list[tuple[Path, Any]] = []
    load = script.np.load

    def noted(place: Any, **options: Any) -> Any:
        """
        開いたファイルを残してから読む関数 (monkeypatch で入れ替えるもの)

        Parameters
        ----------
        place: Any
            ファイルの場所
        options: Any
            開き方

        Returns
        ----------
        values: Any
            読んだ配列
        """
        opened.append((Path(place), options.get("mmap_mode")))
        values = load(place, **options)

        return values

    monkeypatch.setattr(script.np, "load", noted)
    tensors, _ = script.read_data(cfg)
    assert set(tensors["train"]) == names

    # 全ての分割の全ての配列を, 元のファイルを変えない開き方で開いている
    assert all(mode for _, mode in opened)
    assert [mode for _, mode in opened].count("c") == len(names) * len(tensors)

    dataset = script.load_dataset(project / cfg.data.dataset)
    parts = dataset.materials("train")
    for key, part in dict(cfg.data.names).items():
        values = tensors["train"][key]
        assert (values.numpy() == parts[part]).all()
        values.zero_()
        assert parts[part].any() and not values.any()


def test_tables_are_read_as_before(tmp_path: Path) -> None:
    """
    データの無い課題のコードに, 配列を開く関数は入らない
    """
    make_project(composed("heat"), tmp_path / "project")
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    assert "open_values" not in script and "numpy" not in script
