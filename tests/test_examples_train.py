from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from ml_quest import (
    attach_data, example_problem, make_project, project_error, recipe_from,
    record_project
)

# 学習の見本のデータの置き方と学習の呼び方は, 他の骨組みのテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_content_skeleton import TRAINING, model_spec  # noqa: E402
from test_uplift_skeleton import SHORT, only_run, run_script  # noqa: E402

# 見本の名前
SHAPES = "図形の写真の仕分け (自前の学習)"
COUPONS = "クーポンを配る相手 (効果の見積もり)"

# 図形の 1 クラスの枚数と画像の大きさ, クーポンの記録の行の数
COUNT = 30
SIZE = 28
ROWS = 600


def write_shapes(root: Path) -> Path:
    """
    丸と四角を描いた 28 x 28 の画像の 2 クラスのディレクトリを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <クラス>/<画像>.png のディレクトリ
    """
    # 暗い背景に明るい図形 (位置と大きさを少しずつ変える)
    image_module = pytest.importorskip("PIL.Image")
    draw_module = pytest.importorskip("PIL.ImageDraw")
    path = root / "shapes"
    for name in ("circle", "square"):
        (path / name).mkdir(parents=True)
        for index in range(COUNT):
            image = image_module.new("RGB", (SIZE, SIZE), (20, 20, 20))
            draw = draw_module.Draw(image)
            half = 6 + index % 4
            center = 10 + index % 8
            box = (center - half, center - half, center + half,
                   center + half)
            if name == "circle":
                draw.ellipse(box, fill=(230, 200, 60))
            else:
                draw.rectangle(box, fill=(230, 200, 60))
            image.save(path / name / f"{index:03d}.png")

    return path


def write_coupons(root: Path) -> Path:
    """
    無作為にクーポンを配った記録の表の CSV を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        CSV のファイル (customer_id, age, visits, region, coupon, used,
        purchased)
    """
    # visits が多い顧客ほど配ると買う
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    rows = []
    for number in range(ROWS):
        visits = float(rng.uniform(0, 10))
        coupon = int(rng.integers(0, 2))
        lift = (0.5 if visits > 5 else 0.0) * coupon
        rows.append({
            "customer_id": f"c{number:04d}",
            "age": float(rng.uniform(20, 60)), "visits": visits,
            "region": str(rng.choice(["north", "south", "west"])),
            "coupon": coupon,
            "used": coupon * int(rng.integers(0, 2)),
            "purchased": int(rng.uniform() < 0.1 + lift),
        })
    root.mkdir(parents=True, exist_ok=True)
    path = root / "log.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    return path


def test_shapes_example_training(tmp_path: Path) -> None:
    """
    図形の見本から書き出したテンプレートで, 小さな画像で学習し, 推論パッケージが
    作られ検証用の値が数えられることを確かめる関数 (PyTorch と段階のライブ
    ラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 見本の列は ML-EDA の読み込みの列と同じ
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    source = write_shapes(tmp_path)
    problem = example_problem(SHAPES)
    columns = [str(name) for name in eda.load_data(source).frame.columns]
    assert columns == problem["information"]["columns"]
    problem = attach_data(problem, str(source),
                          copy_to=str(tmp_path / "copies"))
    assert project_error(problem) is None

    # 書き出し, データセットと, 形とクラスの数を合わせた定義
    project = tmp_path / "project"
    assert "train.py" in make_project(problem, project)
    start = recipe_from(problem)
    assert start["recipe"]["target"] == "label"
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, start["recipe"], place)
    inputs = eda.model_inputs(place)
    spec = Path(record_project(problem, project)["project"]["model_spec"])
    spec.write_text(
        yaml.safe_dump(model_spec("image", inputs, 0), allow_unicode=True),
        encoding="utf-8"
    )

    # 骨組みを書き換えずに短く学び, 推論パッケージで検証用の値が数えられる
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=3",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/inference"))
    assert len(runs) == 1
    info = yaml.safe_load((runs[0] / "inference.yaml")
                          .read_text(encoding="utf-8"))
    assert info["check"]["split"] == "valid"
    assert info["check"]["value"] is not None, info


def test_coupons_example_training(tmp_path: Path) -> None:
    """
    クーポンの見本から書き出したテンプレートで, 小さな記録の表を仮のモデルで
    学習し, 効果の評価と成果物ができることを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 見本の列と同じ表を入れて書き出す
    for name in ("torch", "ml_eda", "ml_found"):
        pytest.importorskip(name)
    source = write_coupons(tmp_path / "raw")
    problem = attach_data(example_problem(COUPONS), str(source),
                          copy_to=str(tmp_path / "copies"))
    assert project_error(problem) is None
    project = tmp_path / "project"
    assert "train.py" in make_project(problem, project)
    eda = pytest.importorskip("ml_eda")
    start = recipe_from(problem)
    start["recipe"]["steps"] += [{"op": "one_hot", "columns": ["region"]}]
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, start["recipe"], place)

    # 骨組みを書き換えずに短く学び, 効果の評価と成果物が残る
    done = run_script(project, tuple(SHORT))
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = only_run(project)
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "検証用の Qini 係数" in log
    assert (run / "uplift_effects.csv").is_file()
    assert (run / "uplift_estimator.json").is_file()
    assert (run / "evaluations" / "uplift_test.json").is_file()
