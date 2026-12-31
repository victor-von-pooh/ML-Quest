"""
役割「式で組み立てる」で, 大きさを書く所に件数を書いた式を, 小分けの件の数が変わっ
ても同じ値になる式として読むことのテスト
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping, Optional

import numpy as np
import pytest

from ml_quest import answer, attach_data, make_project, new_problem
from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written
from test_compose_training import export_dataset

# 入れたデータの名前から 1 件の形と, 求める値
DATA = {"P": [6], "Q": [5, 3], "I": [1, 8, 8], "x": [1]}
TABLE = np.random.default_rng(1).normal(size=(4, 3))
GIVEN = "本: 求める 4 x 3\nE: モデル P -> 6\n"

# 雑音から画像を作る課題
DRAWN = ("G: モデル 6 -> I と同じ\nz = normal(件数, 6)\n絵 = G(z)\n",
         "近づける: mean((絵 - I)^2)")


def sized_reading(
    rows: str, terms: str = "小さく: mean(abs(答え)^2) + 0 * mean(E(P))",
    uses: Optional[str] = None, data: Mapping[str, list] = DATA
) -> Reading:
    """
    写真と配列と表のある課題で, 書いた行を読む関数

    Parameters
    ----------
    rows: str
        式で使うものに足す行
    terms: str = "小さく: mean(abs(答え)^2) + 0 * mean(E(P))"
        小さくするもの
    uses: Optional[str] = None
        学習の後に使う値
    data: Mapping[str, list] = DATA
        入れたデータの名前から, 1 件の形

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written({
        "names": GIVEN + rows, "terms": f"{terms} + 0 * mean(本)",
        "measures": None, "uses": uses
    }, data=data)

    return reading


def cases(count: int) -> dict[str, Any]:
    """
    決めた件数のデータを作る関数

    Parameters
    ----------
    count: int
        件数

    Returns
    ----------
    held: dict[str, Any]
        名前から PyTorch の値 (求める値も含む)
    """
    torch = pytest.importorskip("torch")
    drawn = np.random.default_rng(0)
    held = {name: torch.tensor(drawn.normal(size=(count, *shape)))
            for name, shape in DATA.items()}

    return {**held, "本": torch.tensor(TABLE)}


def read_value(reading: Reading, held: Mapping[str, Any]) -> Any:
    """
    読んだ式の 答え を, 学習のコードと同じ部品を使って計算する関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    held: Mapping[str, Any]
        名前から, 渡す値

    Returns
    ----------
    value: Any
        計算した PyTorch の値
    """
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    value = scope.Scope(
        held, book.Book({}, reading.values, reading.loops)
    )["答え"]

    return value


@pytest.mark.parametrize("text", [
    # 形を変える計算. 件数を値の形から調べる書き方と, 残りの数を任せる書き方
    "P.reshape(件数, 2, 3)", "torch.reshape(P, (batch_size, 3, 2))",
    "P.view(P.shape[0], 2, -1)", "P.view(-1, P.size(1) // 3, 3)",
    "(P * 2).reshape(len(P), 3, 2)", "I.reshape(件数, -1)",
    "I.flatten(1)", "I.flatten(start_dim=2)", "I.squeeze(1)",
    "torch.squeeze(x, dim=1)",
    # 位置ごとに 1 件とみなして計算し, 件に戻す書き方
    "torch.tanh(Q.reshape(件数 * 5, 3)).reshape(件数, 5, 3)",
    "本[torch.argmin(torch.cdist(Q.reshape(-1, 3), 本), dim=1)]"
    ".reshape(件数, 5, 3)",
    # 続けて書いた呼び出し. 前を直すと後の大きさが分かる
    "torch.cat([P, -P], dim=1).reshape(件数, 4, 3).transpose(1, 2)"
    ".reshape(件数, 12)",
    # 件数だけ並べる値
    "torch.zeros(件数, 3) + P[:, :3]", "I - torch.ones(I.shape[0], 1, 8, 8)",
    "torch.ones(件数)", "torch.zeros((件数, 2, 2))", "2 / torch.ones(件数, 2)",
    # 件どうしの表の, 同じ件の組と, 同じ件の番号
    "torch.eye(件数) * (P @ P.T)",
    "torch.argmax(P @ P.T, dim=1) == torch.arange(件数)",
    "F.cross_entropy(P @ P.T / 2, torch.arange(P.shape[0]))",
    "torch.log_softmax(P @ P.T, dim=1).diagonal()", "torch.diag(P @ P.T)",
    "P[:, None, :].expand(-1, 件数, -1) - P[None].expand(件数, -1, -1)",
    # 長さ 1 の軸を並べる書き方. 元の大きさのままの軸は -1 か 1 で書く
    "x.expand(件数, 6) * P", "x.expand(-1, 6)", "x.repeat(1, 6) * P",
    "本.expand(件数, 4, 3) @ Q.transpose(1, 2)",
    "本[None].repeat(件数, 1, 1)", "本[:1].repeat(件数, 1)",
    "torch.eye(3).unsqueeze(0).expand(件数, 3, 3)",
    "torch.linspace(0, 1, 5).view(1, 5, 1).expand(件数, 5, 2)",
    "torch.tile(x, (1, 6))", "torch.broadcast_to(x, (件数, 6))",
    # 件を選んだ後の値と, 件をつないだ値を並べる書き方
    "P[1:].expand(2, -1, -1)", "P[:-1].repeat(2, 1, 1)",
    "P[1:].expand_as(torch.stack([P[1:], P[:-1]]))",
    "P[1:].view_as(P[:-1])", "torch.cat([P, P]).expand(2, -1, -1)",
    "本[torch.arange(3).expand(件数, 3)]",
    "torch.where((x > 0).expand(件数, 6), P, 0)",
    # ほかの値の大きさにそろえる書き方と, 同じ数を並べる書き方
    "x.expand_as(P) - P", "x.expand(P.shape) - P", "P.reshape(件数, 6)",
    "Q.mean(dim=1, keepdim=True).expand_as(Q)",
    "P.reshape(件数, 3, 2).view_as(P)", "torch.ones(P.shape) - P",
    "torch.zeros(*P.shape) + P", "torch.full((件数, 2), -0.5)",
    "torch.full(P.shape, 2) * P",
    # 件数の無い大きさ
    "torch.zeros((2, 3)) + 1", "torch.eye(6) * 2",
    "torch.linspace(0, 1, 6) * P",
    # 前の軸を ... でまとめる書き方. 3 つ目は, 点ごとに回転の行列を掛ける計算
    "Q[..., 0] * x", "I[..., 1:, ::2]", "Q[0, ..., 1]", "I[...] * 2",
    "(本[:3].mT @ (Q - 本[3])[..., None])[..., 0]", "Q[..., 0][..., 1]",
    # ... と軸を足す None を一緒に書く選び方. 表の列では, 件でなく列を選ぶ
    *(f"{name}[{way}] * 2" for name in ("x", "P", "Q", "I") for way in (
        "..., 0, None", "..., None, 0", "None, ..., 0", "..., 0:1, None",
        "..., None, -1:", "..., None, 0, None"
    )), "x[..., 0, None] * P"
])
def test_sizes_follow_the_number_of_cases(text: str) -> None:
    """
    件数を書いた式は, 小分けの終わりの回と 1 件だけの推論のように件の数が変わって
    も, PyTorch でその件数を渡して計算した値と同じになる
    """
    torch = pytest.importorskip("torch")
    reading = sized_reading(f"答え = {text}".replace("//", "/"))
    assert not reading.faults
    for count in (7, 3, 1):
        held = cases(count)
        value = read_value(reading, held)
        wanted = eval(text, {"torch": torch, "F": torch.nn.functional,
                             "件数": count,
                             "batch_size": count, **held}) * 1.0
        assert value.shape == wanted.shape
        assert value.numpy() == pytest.approx(wanted.numpy())


@pytest.mark.parametrize("text", [
    # 大きさの分からない値と, 2 つの ... と, None の後で選ぶ所
    "値[..., 0]", "P[..., 0, ...]", "P[..., None, 0, ...]"
])
def test_dots_need_the_number_of_axes(text: str) -> None:
    """
    ... は, 軸の数が 1 つに決まる所だけを読む
    """
    reading = sized_reading(f"値 = 表[0]\n答え = {text}")
    assert any("書き方は" in fault.message for fault in reading.faults)


@pytest.mark.parametrize("text, shape", [
    ("normal(件数, 4)", (4,)), ("torch.randn(P.shape[0], 1, 8, 8)", (1, 8, 8)),
    ("uniform(枚数)", ()), ("torch.rand(件数, 1)", (1,)),
    ("randint(500, 件数, 2)", (2,)), ("torch.randn(4, 3) @ 本.T", None)
])
def test_draws_follow_the_number_of_cases(
    text: str, shape: Optional[tuple[int, ...]]
) -> None:
    """
    乱数は, 渡した件の数だけ, 1 件ごとに違う値を引く
    """
    reading = sized_reading(f"答え = {text}")
    assert not reading.faults
    for count in (7, 1):
        value = read_value(reading, cases(count))
        assert value.shape == ((4, 4) if shape is None else (count, *shape))
        assert count == 1 or len(value.unique()) > 2


@pytest.mark.parametrize("text, words", [
    # 値の数が合わない所と, 件の並ばない値
    ("reshape(P, 件数, 4)",
     "P は 1 件に 6 個、書いた大きさは 1 件に 4 個です。"),
    ("reshape(本, 件数, 3)", "本 (4 x 3) は、件ごとの値ではないので、"),
    # 件数の倍数でない大きさ
    ("reshape(P, 件数 + 1, 6)", "の「件数 + 1」は、大きさに書けません。"),
    ("reshape(P, 件数 - 1, -1)", "の「件数 - 1」は、大きさに書けません。"),
    ("reshape(P, 2 * (件数 + 1), 3)",
     "の「2 * (件数 + 1)」は、大きさに書けません。"),
    ("reshape(P, 件数 / 2, 12)", "「件数 * 2」のように整数を掛けた数だけです。"),
    ("reshape(P @ transpose(P), 件数, 件数, 1)", "件数を書ける所は 1 つです。"),
    # 大きさでない所
    ("sum(x) / 件数", "件ごとの平均は、mean(sum(x^2, dim=1)) のように、"),
    ("arange(件数) * x[:, 0]", "データに番号の列を足してください。"),
    ("ce(P, arange(件数))", "ce(M, arange(件数)) のように 1 つの式に"),
    # 書き忘れた行の名前かもしれないもの
    ("reshape(P, B, 2, 3)", "B という名前がありません。"),
    ("zeros(N, 3) + P[:, :3]", "N は、式では使えません。")
])
def test_counts_with_other_meanings_stop(text: str, words: str) -> None:
    """
    件数の意味が 1 つに決まらない式は, 黙って読まずに, 理由を伝えて止める
    """
    fault, = sized_reading(f"答え = {text}").faults
    assert words in fault.message


@pytest.mark.parametrize("text", [
    # 長さが 1 でない軸を繰り返す書き方
    "torch.tile(本, (件数, 1))", "P.repeat(1, 2)", "x.repeat(6, 1)",
    # NumPy では, 値を 1 つずつ軸 1 に 4 回並べる書き方
    "本[:1].repeat(4, 1)",
    # 合わない大きさ
    "本.expand(件数, 4, 5)", "x.expand(件数, 6, 2)", "本.expand_as(Q)",
    "P.view_as(Q)",
    # クラスの軸が終わりではない cross entropy と, 割合を渡す cross entropy
    "F.cross_entropy(Q, x)", "F.cross_entropy(P, softmax(P, dim=1))"
])
def test_spreads_with_other_meanings_stop(text: str) -> None:
    """
    長さ 1 の軸を並べる計算と言い切れない書き方は, 黙って読まずに止める
    """
    assert sized_reading(f"答え = {text}").faults


def test_unknown_sizes_are_told_with_the_rest() -> None:
    """
    公開の文のモデルのように, 大きさが行だけでは分からない値では, -1 の書き方を伝え
    る. そのとおりに書くと読める
    """
    rows = ("f: 既製のモデル sentence-transformers/all-MiniLM-L6-v2\n"
            "W: 求める 96\n形 = reshape(f(text), {}, 4, 96) @ W")
    faults, fixed = (read_written({
        "names": rows.format(count), "terms": "a: mean(形^2)",
        "measures": None, "uses": None
    }, data={"text": None, "y": [1]}).faults for count in ("件数", "-1"))
    assert "「reshape(f(text), -1, 4, 96)」のように" in faults[0].message
    assert not fixed


def test_no_data_has_no_count() -> None:
    """
    データも座標も無い課題では, 件数が決まらないことを伝えて止める
    """
    reading = read_written({
        "names": "p: 求める 6\nq = reshape(p, 件数, 3)", "terms": "a: sum(q^2)",
        "measures": None, "uses": None
    })
    assert "件数は決まりません。" in reading.faults[0].message


def test_named_count_is_the_number() -> None:
    """
    使う人が「件数: 6」と書いた行があれば, その数として読む
    """
    reading = sized_reading("件数: 6\n答え = zeros(件数, 6) + eye(件数)")
    assert not reading.faults
    assert reading.values["答え"] == "zeros(件数, 6) + eye(件数)"


def test_states_keep_the_axis_of_cases() -> None:
    """
    繰り返しの始めの値と, 終わりの状態の形を変える式でも件数を読む
    """
    reading = sized_reading(
        "s: 4 回, 始め zeros(件数, 6), 次 0.5 * s + P\n"
        "答え = reshape(s[-1], 件数, 2, 3)"
    )
    assert not reading.faults
    for count in (7, 1):
        held = cases(count)
        value = read_value(reading, held)
        assert value.numpy() == pytest.approx(
            (held["P"] * 1.875).reshape(count, 2, 3).numpy()
        )


@pytest.mark.parametrize("use, formula", [
    # 学習でも使う途中の量を通した式と, 使う値だけのための途中の量
    ("絵", "G(normal(件数, 6))"), ("mean(絵, dim=1)",
                                   "mean(G(normal(件数, 6)), dim=1)"),
    ("新", "新"),
    # 同じ乱数を 2 か所で使う式と, データも使う式は, 渡した件の数だけ作る
    ("絵 * z[:, :1, None, None]", None), ("絵 - I", "絵 - I")
])
def test_made_values_keep_the_free_count(
    use: str, formula: Optional[str]
) -> None:
    """
    乱数だけから作る使う値は, 学習でも使う乱数から作っていても, 使うときに作る数を
    決められる
    """
    names, terms = DRAWN
    fresh = "新 = G(uniform(件数, 6))" if use == "新" else ""
    reading = sized_reading(names + fresh, f"{terms} + 0 * mean(E(P))",
                            f"作る: {use}")
    assert not reading.faults
    assert "noise(P)" in reading.values["z"]
    assert reading.values.get("新", "") == fresh[4:]
    if formula is not None:
        assert reading.uses["作る"]["formula"] == formula
    else:
        assert "件数" not in reading.uses["作る"]["formula"]


def test_train_and_infer_with_any_number_of_cases(tmp_path: Path) -> None:
    """
    件数を書いた課題は, 終わりの回だけ件の少ない小分けで学習を終え, 1 件だけを渡し
    た推論が, まとめて渡した推論と同じ値になる. 雑音から作る値は, 好きな数だけ作れ
    る
    """
    for module in ("torch", "ml_found.compose", "ml_modelcontrol"):
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    image_module = pytest.importorskip("PIL.Image")
    drawn, folder = np.random.default_rng(0), tmp_path / "images"
    folder.mkdir()
    for index in range(23):
        image_module.fromarray(
            drawn.integers(0, 255, (8, 8), dtype=np.uint8)
        ).save(folder / f"{index:02}.png")
    problem = new_problem("件数を書いた課題")
    answers = {
        "issue.kind": "build", "issue.pain": "絵を小さな表で表したい。",
        "ml.use": True, "ml.parts.0.keeps": ["solution"],
        "ml.parts.0.what": "式の値を小さくする値",
        "ml.parts.0.role": "compose"
    }
    for key, value in answers.items():
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(folder),
                          copy_to=str(tmp_path / "copies"))
    texts = {
        "names": "E: モデル image -> 9\nG: モデル 3 x 3 -> image と同じ\n"
                 "向き = reshape(E(image), 件数, 3, 3)\n"
                 "絵 = G(向き) + zeros(件数, 1, 8, 8)",
        "terms": "戻す: mse(絵, image.view(image.shape[0], 1, 8, 8))",
        "uses": "表: 向き\n作る: G(reshape(normal(件数, 9), 件数, 3, 3))"
    }
    for key, value in texts.items():
        problem = answer(problem, f"ml.parts.0.compose.{key}", value)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=2", "data.batch_size=4",
         "experiment.device=cpu"], cwd=project, capture_output=True, text=True,
        timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]

    place = next((project / "outputs").glob("*/*/*")) / "inference"
    table, made = json.loads(
        (place / "formulas.json").read_text("utf-8")
    )["formulas"]
    single = tmp_path / "single"
    single.mkdir()
    shutil.copy(folder / "05.png", single)
    whole, alone = (
        saved_values(inference, place / table["bundle"], str(source),
                     tmp_path / f"values_{source.name}")
        for source in (folder, single)
    )
    assert (len(whole), len(alone)) == (23, 1)
    assert alone[0] == pytest.approx(whole[5], abs=1e-5)
    for count in (1, 5):
        assert len(saved_values(
            inference, place / made["bundle"], {"count": count, "seed": 0},
            tmp_path / f"made_{count}"
        )) == count


def saved_values(
    inference: Any, bundle: Path, source: Any, place: Path
) -> list[np.ndarray]:
    """
    推論の結果を書き出し, 1 件ごとの値を読む関数

    Parameters
    ----------
    inference: Any
        ML-Inference
    bundle: Path
        推論パッケージ
    source: Any
        渡す値
    place: Path
        書き出す場所

    Returns
    ----------
    values: list[np.ndarray]
        渡した順の, 1 件の値
    """
    inference.write_result(inference.infer(bundle, source), place)
    values = [np.load(path) for path in sorted(place.rglob("*.npy"))]

    return values
