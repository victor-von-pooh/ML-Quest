"""
役割「式で組み立てる」の, 学習の後に使う値の行のうち, 点の並びを道の形の図でも残す
行と, 列に付ける名前のテスト
"""
from typing import Optional

import pytest

from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import Reading
from ml_quest.compose_skeleton import result_lines

# 操作を求めて台車を動かす課題, 時刻から場所を出す課題, 表の 2 列から高さを出す課
# 題, 1 件ごとに道を出す課題の, 式で使うもの, 小さくするもの, データの形
TASKS = {
    "cart": ("操作: 求める 20 x 2, -1..1\n"
             "向き: 20 回, 始め 0, 次 向き + 0.1 * 操作[step, 1]\n"
             "x: 20 回, 始め 0, 次 x + 0.1 * cos(向き)\n"
             "y: 20 回, 始め 0, 次 y + 0.1 * sin(向き)\n"
             "場所 = stack(x, y, dim=1)\n手本 = stack(x, 0 * y, dim=1)",
             "近く: (x[-1] - 1)^2 + (y[-1] - 1)^2", None),
    "ring": ("t: 0..1\nu: モデル t -> 1\nv: モデル t -> 1",
             "差: mean((u - t)^2 + (v - t)^2)", None),
    "land": ("f: モデル 横, 奥 -> 1", "差: mse(f(横, 奥), 高さ)",
             {"横": [1], "奥": [1], "高さ": [1]}),
    "arm": ("f: モデル 出発 -> 40\n道 = reshape(f(出発), -1, 20, 2)",
            "差: mse(道, 正解)", {"出発": [2], "正解": [20, 2]})
}


def read(name: str, uses: str) -> Reading:
    """
    課題の行と, 学習の後に使う値の行を読む関数

    Parameters
    ----------
    name: str
        課題の名前 (TASKS の鍵)
    uses: str
        学習の後に使う値の行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    names, terms, data = TASKS[name]
    reading = read_compose(names, terms, data=data, uses=uses)

    return reading


@pytest.mark.parametrize(("name", "line", "title", "found"), [
    ("cart", "通った道 (道): stack(x, y, dim=1)", "通った道",
     {"path": True, "columns": ["x", "y"]}),
    # 途中の量の名前でも, 並べた名前が列の名前になる
    ("cart", "通った道 (軌跡、手本 と並べる): 場所", "通った道",
     {"path": True, "columns": ["x", "y"], "beside": ["手本"]}),
    ("cart", "通った道 (手本 と並べる、道の形): stack(x, y, dim=-1)", "通った道",
     {"path": True, "columns": ["x", "y"], "beside": ["手本"]}),
    # 式を並べた列と, 名前が重なる列は, 書いた人にしか名前が分からない
    ("cart", "通った道 (道): stack(x, 2 * y, dim=1)", "通った道",
     {"path": True}),
    ("cart", "通った道 (道): stack(x, x, dim=1)", "通った道", {"path": True}),
    ("cart", "操作の形 (道): 操作", "操作の形", {"path": True}),
    # 縦に並べた値と, 1 点だけの値の列には, 名前を付けない
    ("cart", "着いた所: stack(x[-1], y[-1])", "着いた所", {}),
    ("cart", "全て: stack(x, y)", "全て", {}),
    ("ring", "輪 (経路): cat(u, v, dim=1)", "輪",
     {"path": True, "columns": ["u", "v"]}),
    # 道でない値の列にも名前を付ける
    ("land", "表: cat(横, 奥, dim=1)", "表", {"columns": ["横", "奥"]}),
    ("land", "表: stack(横, 奥, dim=1)", "表", {}),
    # 「道」という名前の値を並べるときは, 印とみなさない
    ("arm", "正しい道 (道, 出発 と並べる): 正解", "正しい道",
     {"beside": ["道", "出発"]}),
    ("arm", "動き (道、正解 と並べる): 正解 + 道", "動き",
     {"beside": ["道", "正解"]}),
    ("arm", "動き (軌道、正解 と並べる): 道", "動き",
     {"path": True, "beside": ["正解"]}),
    # 印の語が入るだけの括弧は, 名前の一部
    ("arm", "動き (道の途中): 道", "動き (道の途中)", {})
])
def test_route_is_read(name: str, line: str, title: str, found: dict) -> None:
    """
    「道」と書いた値を ML-Found の path に, 並べた名前を columns に読む

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    title: str
        使う値の名前
    found: dict
        ML-Found の uses の 1 つのうち, 式のほかの項目

    Returns
    ----------
    None
    """
    reading = read(name, line)
    assert [fault.sentence for fault in reading.faults] == []
    use = dict(compose_config(reading)["uses"][title])
    assert use.pop("formula") and use == found


@pytest.mark.parametrize(("line", "told", "example"), [
    ("通った道: stack(x, y, dim=1)", "名前の後に「(道)」と書くと、道の形の図でも",
     "通った道 (道): stack(x, y, dim=1)"),
    ("通った道 (手本 と並べる): 場所", "道の形の図でも見られます。",
     "通った道 (道, 手本 と並べる): 場所"),
    ("通った道 (道): 場所", None, ""),
    ("操作: 操作", None, ""), ("横だけ: x", None, "")
])
def test_unmarked_route_is_asked(
    line: str, told: Optional[str], example: str
) -> None:
    """
    繰り返しの状態を並べた値は, 位置でないこともあるので, 黙って道の図にせず, 書き
    方を伝える. 書き足した行を写すと, 道の図になる

    Parameters
    ----------
    line: str
        使う値の行
    told: Optional[str]
        文の一部 (伝えないなら None)
    example: str
        「道」と書き足した行

    Returns
    ----------
    None
    """
    notes = [note for note in read("cart", line).notes if note.field == "uses"]
    assert len(notes) == (told is not None)
    if told:
        assert told in notes[0].message and notes[0].example == example
        use, = read("cart", example).uses.values()
        assert use["path"] is True


@pytest.mark.parametrize(("line", "told"), [
    ("通った道 (道): stack(x, y)", "「stack(x, y, dim=1)」のように並べます。"),
    ("通った道 (道): x", "2 列か 3 列の値にしてください。"),
    ("通った道 (道、輪郭): 場所", "「道」と「立体」や「輪郭」は、どちらか 1 つ"),
    ("通った道 (音 16000 Hz、道): 場所", "「音」と「道」は、どちらか 1 つ"),
    ("道すじ (道): 場所\n道すじ (道): 場所",
     "「道すじ 2 (道): 場所」のように書きます。")
])
def test_wrong_route_is_told(line: str, told: str) -> None:
    """
    道の図にできない値は, 書き出す前に, 使う値の行の直す所として伝える

    Parameters
    ----------
    line: str
        使う値の行
    told: str
        文の一部

    Returns
    ----------
    None
    """
    fault, = read("cart", line).faults
    assert fault.field == "uses" and told in fault.sentence


@pytest.mark.parametrize(("line", "path", "columns"), [
    ("通った道 (道、手本 と並べる): 場所", True, ["x", "y"]),
    ("端 (道): stack(x[:-1], y[:-1], dim=1)", True, None),
    ("向きと横: stack(向き, x, dim=1)", False, ["向き", "x"])
])
def test_route_is_accepted(
    line: str, path: bool, columns: Optional[list[str]]
) -> None:
    """
    読んだ行を ML-Found がそのまま受け取り, 列の名前の数が値の列の数と合う

    Parameters
    ----------
    line: str
        使う値の行
    path: bool
        道の形の図でも残すか
    columns: Optional[list[str]]
        列の名前 (式から決まらなければ None)

    Returns
    ----------
    None
    """
    pytest.importorskip("torch")
    found = pytest.importorskip("ml_found.compose.definition")
    config = compose_config(read("cart", line))
    use, = config["uses"].values()
    assert (use.get("path", False), use.get("columns")) == (path, columns)
    assert found.definition_errors(config) == []


def test_route_is_told_in_readme() -> None:
    """
    道の図で残す値があるときだけ, README に図の名前と印の読み方を書く
    """
    for line, told in (("通った道 (道): 場所", True), ("通った道: 場所", False)):
        text = "\n".join(result_lines(read("cart", line), False, False))
        assert ("`_path` が付く" in text) is told
