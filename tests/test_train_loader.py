from pathlib import Path
import re

import pytest

from ml_quest import example_problem, make_project
from ml_quest.examples import EXAMPLES
from ml_quest.loaders import TRAIN_LOADER, add_train_loader

# 学習の DataLoader を作る関数を足す前の, main を持つ小さなスクリプト
SCRIPT = """import torch


def main() -> None:
    loader = make_train_loader(range(9), 4)


if __name__ == "__main__":
    main()
"""


def load_maker() -> object:
    """
    書き出すスクリプトに足す make_train_loader を読み込む関数

    Returns
    ----------
    maker: object
        make_train_loader (torch が無ければテストを飛ばす)
    """
    data = pytest.importorskip("torch.utils.data")
    names: dict = {"DataLoader": data.DataLoader}
    exec(TRAIN_LOADER, names)
    maker = names["make_train_loader"]

    return maker


def test_add_train_loader() -> None:
    """
    学習の DataLoader を作る関数を, 使うスクリプトの main の前にだけ
    1 度足すことを確認する関数

    Returns
    ----------
    None
    """
    found = add_train_loader(SCRIPT)
    assert found.count("def make_train_loader(") == 1
    assert found.index("def make_train_loader(") < found.index("def main(")
    assert add_train_loader(found) == found
    compile(found, "train.py", "exec")

    # 使わないスクリプトには足さない
    plain = SCRIPT.replace("make_train_loader(range(9), 4)", "None")
    assert add_train_loader(plain) == plain


@pytest.mark.parametrize("rows, kept", [(9, 8), (10, 10), (8, 8), (1, 1)])
def test_train_loader_rows(rows: int, kept: int) -> None:
    """
    件数をバッチの大きさで割った余りが 1 のときだけ最後のバッチを捨て,
    他のときは件数が減らないことを確認する関数

    Parameters
    ----------
    rows: int
        学習用の件数 (バッチの大きさは 4)
    kept: int
        1 エポックで学習に使う件数

    Returns
    ----------
    None
    """
    torch = pytest.importorskip("torch")
    maker = load_maker()
    data = torch.utils.data.TensorDataset(torch.arange(rows))
    loader = maker(data, 4, generator=torch.Generator().manual_seed(0))
    assert sum(len(batch) for (batch,) in loader) == kept


def test_batch_norm_trains() -> None:
    """
    BatchNorm1d を含むモデルを, 余りが 1 の件数で学習しても止まらない
    ことを確認する関数 (そのまま分けると最後のバッチが 1 件で止まる)

    Returns
    ----------
    None
    """
    torch = pytest.importorskip("torch")
    maker = load_maker()
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 5), torch.nn.BatchNorm1d(5),
        torch.nn.Linear(5, 1)
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    data = torch.utils.data.TensorDataset(torch.randn(9, 3),
                                          torch.randn(9, 1))

    def train(loader: object) -> None:
        model.train()
        for x, y in loader:
            loss = torch.nn.functional.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    train(maker(data, 4))
    # 最後のバッチを捨てなければ止まる (確かめ方が働いていることの確認)
    with pytest.raises(ValueError, match="more than 1 value"):
        train(torch.utils.data.DataLoader(data, batch_size=4))


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_scripts_use_train_loader(name: str, tmp_path: Path) -> None:
    """
    問題の例から書き出した学習のスクリプトが, 学習用の DataLoader を全て
    make_train_loader で作ることを確認する関数

    Parameters
    ----------
    name: str
        問題の例の名前
    tmp_path: Path
        書き出す場所

    Returns
    ----------
    None
    """
    problem = example_problem(name)
    try:
        make_project(problem, tmp_path / "project", accept_errors=True)
    except ValueError as error:
        # 機械学習を使わない問題は学習のスクリプトを書き出さない
        assert "機械学習を使わない" in str(error)
        return
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    assert script.count("def make_train_loader(") == 1
    # 行を混ぜる DataLoader は make_train_loader の中の 1 つだけ
    assert len(re.findall(r"shuffle=True", script)) == 1
    compile(script, "train.py", "exec")
