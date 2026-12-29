# 役割「式で組み立てる」の, 学習の後に使う値の表に並べる行の名前. グラフのデータで
# は, 値だけの表だと, どの交差点や変電所の値かが分からない. データの分析が書き出し
# たデータセットに残っている元の名前を, 学習のコードから渡す
import ast
from typing import Iterable, Mapping, Optional

from ml_quest.compose_lines import Reading
from ml_quest.compose_names import EDGE_COUNT, NODE_COUNT, is_one_network
from ml_quest.compose_shapes import PER_ROWS, Shapes, formula_texts
from ml_quest.compose_sides import first_side
from ml_quest.formula_syntax import DRAWS

# 何ごとの値かから, 頂点の表, 辺の表, グラフの表の名前 (推論パッケージに渡す表の名
# 前と同じ)
TABLES = {"node": "nodes", "edge": "edges", "graph": "graphs"}

# 分けたグラフと, つなげて使うグラフの名前を取り出す関数
NAMES_PART = '''

def read_names(cfg: Any, split: str) -> dict:
    """
    使う値の表に並べる, 頂点と辺とグラフの名前を取り出す関数

    Parameters
    ----------
    cfg: Any
        config (data.dataset)
    split: str
        分割の名前

    Returns
    ----------
    names: dict
        何ごとの値か (compose の uses の rows) から, 列の見出しと, 上の行から順の
        名前
    """
    dataset = load_dataset(PROJECT_DIR / cfg.data.dataset)
    nodes, parts = dataset.table("nodes", split), dataset.joined(split)
    spots, owners = (nodes[key].to_numpy() for key in ("node", "graph"))
    starts, ends = (parts[key][:].numpy() for key in ("src", "dst"))
    names = {
        "node": {"グラフの名前": owners, "頂点の名前": spots},
        "edge": {"グラフの名前": owners[starts],
                 "始点の名前": spots[starts], "終点の名前": spots[ends]},
        "graph": {"グラフの名前": dataset.table("graphs", split)["graph"]}
    }

    return names
'''

# 1 枚だけのグラフの名前を取り出す関数
ONE_NAMES_PART = '''

def read_names(cfg: Any) -> dict:
    """
    使う値の表に並べる, 頂点と辺の名前を取り出す関数

    Parameters
    ----------
    cfg: Any
        config (data.dataset)

    Returns
    ----------
    names: dict
        何ごとの値か (compose の uses の rows) から, 列の見出しと, 上の行から順の
        名前
    """
    dataset = load_dataset(PROJECT_DIR / cfg.data.dataset)
    spots, parts = dataset.table("nodes")["node"].to_numpy(), dataset.whole()
    names = {
        "node": {"頂点の名前": spots},
        "edge": {"始点の名前": spots[parts["src"].numpy()],
                 "終点の名前": spots[parts["dst"].numpy()]}
    }

    return names
'''


def is_parted(reading: Reading) -> bool:
    """
    グラフを 1 枚ずつに分けて, 学習用と検証用にする課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    parted: bool
        2 枚以上のグラフからモデルを学習するなら True. 1 枚を分けずに使う課題と,
        全てのグラフから 1 つの答えを決める課題では False
    """
    parted = bool(reading.graph and reading.networks) and not (
        is_one_network(reading.graph)
    )

    return parted


def row_tables(
    traits: Mapping[str, Mapping], names: Iterable[str]
) -> dict[str, dict[str, str]]:
    """
    式で使う名前から, 何の表の 1 行ごとの値かを引く表を作る関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録
    names: Iterable[str]
        式で使う名前

    Returns
    ----------
    tables: dict[str, dict[str, str]]
        名前から, table (表の名前) と, 番号なら points_to (行を指す表の名前)
    """
    tables = {
        name: {"table": TABLES[traits[name]["per"]],
               **({"points_to": TABLES[traits[name]["points_to"]]}
                  if traits[name].get("points_to") else {})}
        for name in names
    }

    return tables


def rows_side(shapes: Shapes, tree: ast.AST) -> Optional[str]:
    """
    使う値の 1 行が, 頂点, 辺, グラフのどれの値かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        使う値の構文木

    Returns
    ----------
    side: Optional[str]
        node, edge, graph のどれか (グラフのデータでないか, 決められなければ
        None)
    """
    graph = shapes.reading.graph
    if not graph:
        return None
    if is_one_network(graph):
        shapes = counted_shapes(shapes)

    return first_side(shapes.tree(tree))


def counted_shapes(shapes: Shapes) -> Shapes:
    """
    1 枚だけのグラフで, 「40 x 1」のように数を書いて求める値を, その数だけある頂
    点か辺ごとの値とみなした, 名前ごとの大きさを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ

    Returns
    ----------
    counted: Shapes
        名前ごとの大きさ. 頂点と辺が同じ数なら, 違う名前を並べないように, 数の
        ままにする
    """
    graph, held = shapes.reading.graph, {}
    counts = {graph[name].get("count"): PER_ROWS[per]
              for per, name in (("node", NODE_COUNT), ("edge", EDGE_COUNT))}
    for name in shapes.reading.unknowns if len(counts) == 2 else ():
        first, *others = shapes.named(name) or [None]
        if first in counts:
            held[name] = [counts[first], *others]
    counted = Shapes(shapes.reading, shapes.data, shapes.place, held)

    return counted


def is_named(reading: Reading) -> bool:
    """
    行の名前を並べる使う値があるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    named: bool
        あるか
    """
    named = any("rows" in item for item in reading.uses.values())

    return named


def names_part(reading: Reading) -> str:
    """
    学習のスクリプトの, 行の名前を取り出す関数を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    text: str
        関数 (名前を並べる使う値が無ければ空)
    """
    if not is_named(reading):
        return ""
    text = ONE_NAMES_PART if is_one_network(reading.graph) else NAMES_PART

    return text


def names_argument(reading: Reading, split: bool) -> str:
    """
    学習のスクリプトの, 学習する関数に行の名前を渡す引数を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    split: bool
        データを分割して使うか

    Returns
    ----------
    text: str
        前に「, 」の付いた引数 (名前を並べる使う値が無ければ空)
    """
    if not is_named(reading):
        return ""
    if split:
        return (", row_names={\n        split: read_names(cfg, split) "
                "for split in info[\"splits\"]\n    }")
    given = "" if is_one_network(reading.graph) else ", \"train\""
    text = f",\n{' ' * 22}row_names=read_names(cfg{given})"

    return text


def listed_text(reading: Reading) -> str:
    """
    README に書く, 使う値の表に何件が並ぶかの文を返す関数

    ML-Found は, 長さの違う列の値と, 乱数から作る値だけを 200 件で切る

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    text: str
        「。」で閉じない文
    """
    if reading.sequences:
        return "表は始めの 200 件まで"
    texts = (*formula_texts(reading),
             *(item["formula"] for item in reading.uses.values()))
    drawn = any(f"{name}(" in text for name in DRAWS for text in texts)
    text = "表には, 100 万マスまで全ての件が並ぶ" + (
        " (乱数だけから作る値は 200 件まで)" if drawn else ""
    ) + (". どの頂点や辺の値かは, 名前の列で分かる" if is_named(reading) else "")

    return text
