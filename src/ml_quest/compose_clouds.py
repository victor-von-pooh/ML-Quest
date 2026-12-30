# 点の集まりを比べる式 (dist と chamfer) の, 止まらずに進むが, 思ったとおりの計算
# でないかもしれない行を見つけて, 確認の文を足す部分
import ast
import math
from typing import Iterable, Iterator, Mapping, Optional

from ml_quest.compose_fit import outer_rows, value_text
from ml_quest.compose_laws import followed_row
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_names import CONTENT_NAMES
from ml_quest.compose_shapes import (
    Shapes, Size, Sizes, formula_texts, is_rows, passed_trees
)
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import parse_formula

# 点群の, 種類の名前 (content_kind_of の値)
CLOUD = "pointcloud"

# 学習の設定の data.batch_size の既定 (compose_skeleton の BATCH_SIZE と同じ数.
# あちらはこのファイルを使う側なので読めない)
ITEMS = 64

# dist の表の 1 組に要るメモリ (32 ビットの 3 次元の点で, 勾配まで計算したときに測っ
# た量) と, 知らせる量の下限 (どちらもバイト)
PAIR_BYTES, HEAVY_BYTES = 26, 10 ** 9

# 点の数が点群ごとに違うときに, そろえる数の上限
MOST_POINTS = 1024


def even_count(
    reading: Reading, trait: Optional[Mapping]
) -> Optional[int]:
    """
    点の数が点群ごとに違うデータで, レシピの下書きがそろえる点の数を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    trait: Optional[Mapping]
        点群の, データを入れたときの形の記録 (無ければ None)

    Returns
    ----------
    count: Optional[int]
        点群を受け取るモデルの行に書いた数. 書いていなければ, 多い 2 つの点の
        数のうち少ない方を超えない 2 の累乗 (同じ点を重ねずに済み, 上限は
        MOST_POINTS). 点の数がそろっているか, 形が分からなければ None
    """
    found = (trait or {}).get("uneven")
    if not found:
        return None
    written = [port["shape"][0] for network in reading.networks.values()
               for port in network["inputs"].values()
               if port.get("data") == CONTENT_NAMES[CLOUD]
               and len(port.get("shape") or []) == 2]
    fewest = max(min(shape[0] for shape in found), 1)
    count = written[0] if written else min(
        2 ** (fewest.bit_length() - 1), MOST_POINTS
    )

    return count


def cloud_names(
    kind: Optional[str], traits: Mapping[str, Mapping]
) -> list[str]:
    """
    入れたデータのうち, 点群の, 式で使う名前を返す関数

    Parameters
    ----------
    kind: Optional[str]
        1 件の中身の種類
    traits: Mapping[str, Mapping]
        データを入れたときの形の記録

    Returns
    ----------
    names: list[str]
        件の点群と, 写真などと組にした点群の名前
    """
    names = [CONTENT_NAMES[CLOUD]] if kind == CLOUD else []
    names += [name for name, trait in traits.items()
              if trait.get("kind") == CLOUD]

    return names


def mark_clouds(
    rows: Mapping[str, dict], shapes: Shapes, given: Iterable[str]
) -> None:
    """
    モデルが受け取るものと出すもののうち, 順番の無い点の集まりに, その種類を書き足
    す関数

    種類が無いと, 点の番号を時刻とみなすモデルになる. 番号の近い点どうしが近くに並
    び, 作った形が 1 本の曲線になる

    Parameters
    ----------
    rows: Mapping[str, dict]
        モデルの名前から, config の networks に書く形 (足す先)
    shapes: Shapes
        名前ごとの大きさ
    given: Iterable[str]
        入れたデータのうち, 点群の, 式で使う名前

    Returns
    ----------
    None
    """
    reading, book = shapes.reading, shapes.book
    clouds = {*given}
    trees = [parse_formula(text, reading.models, True)
             for text in formula_texts(reading)]
    made = [part for tree in trees for node in ast.walk(tree)
            if isinstance(node, ast.Call) and node.func.id == "chamfer"
            for item in node.args for part in added_parts(book, item)]
    clouds.update(map(ast.unparse, made))
    for name, row in rows.items():
        if "outputs" not in row:
            continue
        ports = [*row["outputs"].values()]
        for part in made:
            index = output_index(shapes, name, part)
            if index is not None and index < len(ports):
                mark_cloud(ports[index])
        for port, passed in zip(row["inputs"].values(),
                                passed_trees(reading, name)):
            if any(ast.unparse(part) in clouds for tree in passed
                   for part in added_parts(book, tree)):
                mark_cloud(port)


def mark_cloud(port: dict) -> None:
    """
    点の集まりの種類を, まだ種類の無い所に書き足す関数

    Parameters
    ----------
    port: dict
        受け取るものか出すもの (データと同じ形にする所は, 形が無いことがある)

    Returns
    ----------
    None
    """
    if len(port.get("shape") or (0, 0)) == 2 and not port.get("complex"):
        port.setdefault("kind", "points")


def added_parts(book: Book, tree: ast.expr) -> list[ast.expr]:
    """
    点の集まりを動かすか, 座標の列だけを選んだ式から, 元の点の集まりの候補を集め
    る関数

    Parameters
    ----------
    book: Book
        途中の量の式
    tree: ast.expr
        点の集まりの式

    Returns
    ----------
    parts: list[ast.expr]
        四則演算でつないだ値と, 列を選ぶ前の値の構文木 (途中の量の名前は, その
        式に替える)
    """
    inner = followed_row(book, tree)
    sides = [inner.left, inner.right] if isinstance(inner, ast.BinOp) else (
        [inner.operand] if isinstance(inner, ast.UnaryOp)
        else [inner.value] if isinstance(inner, ast.Subscript)
        and isinstance(inner.slice, ast.Tuple) else []
    )
    parts = [inner] if not sides else [
        part for side in sides for part in added_parts(book, side)
    ]

    return parts


def output_index(
    shapes: Shapes, name: str, tree: ast.expr
) -> Optional[int]:
    """
    式が, モデルの何番目の出すものかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        モデルの名前
    tree: ast.expr
        式の構文木

    Returns
    ----------
    index: Optional[int]
        番号 (0 から. このモデルの出すものでなければ None)
    """
    index = 0
    if isinstance(tree, ast.Subscript) and isinstance(
        tree.slice, ast.Constant
    ):
        tree, index = tree.value, tree.slice.value
    written = shapes.reading.models[name].get("outputs") or []
    if isinstance(tree, ast.Name) and tree.id in written:
        return written.index(tree.id)
    called = tree.func if isinstance(tree, ast.Call) else tree
    own = isinstance(called, ast.Name) and called.id == name

    return index if own else None


def note_clouds(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> list[Fault]:
    """
    点の集まりを比べる式について, 確認を求める文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        データを入れたときの形の記録

    Returns
    ----------
    notes: list[Fault]
        行ごとに 1 つまでの確認の文
    """
    # 点の数が点群ごとに違うデータは, 下書きの手順でそろえた後の形で確認する
    cloud = CONTENT_NAMES[CLOUD]
    count = even_count(reading, traits.get(cloud))
    if count is not None and data.get(cloud, []) is None:
        data = {**data, cloud: [count, 3]}
    shapes, notes = Shapes(reading, data), []
    for place, name, tree in written_trees(shapes):
        calls = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and node.func.id in ("dist", "chamfer")]
        message = next(filter(None, (
            check(shapes, node) for node in calls
            for check in (lone_text, heavy_text)
        )), "")
        if message:
            number, shown = reading.lines[place, name]
            notes.append(Fault(place, number, shown, message))

    return notes


def written_trees(shapes: Shapes) -> Iterator[tuple[str, str, ast.expr]]:
    """
    繰り返しの外の式を, 書いた所と名前を付けて 1 つずつ返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ

    Yields
    ----------
    row: tuple[str, str, ast.expr]
        書いた所 (names, terms, measures), 名前, 式の構文木
    """
    reading, book = shapes.reading, shapes.book
    written = [(place, name, parse_formula(item["formula"], reading.models,
                                           True))
               for place in ("terms", "measures")
               for name, item in getattr(reading, place).items()]
    for name in outer_rows(book, [tree for _, _, tree in written]):
        yield "names", name, book.rows[name]
    yield from written


def lone_text(shapes: Shapes, node: ast.Call) -> str:
    """
    1 件に 1 つの点だけの値を, 件ごとの点の集まりと比べる式の, 確認の文を返す関数

    軸が 2 つの値は, 全ての件で同じ 1 つの形とみなされる. 1 つの形を求める課題で
    は正しいので, 先頭の軸に件が並ぶ値だけを伝える

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        dist か chamfer の呼び出し

    Returns
    ----------
    text: str
        確認の文 (そういう式でなければ空)
    """
    sizes = [shapes.tree(item) for item in node.args]
    if len(sizes) < 2 or None in sizes:
        return ""
    (few, count), (_, wide) = sorted(
        zip(node.args, sizes), key=lambda pair: len(pair[1])
    )
    if len(count) != 2 or len(wide) != 3 or not is_rows(count[0]) or (
        count[0] != wide[0]
    ):
        return ""
    name = ast.unparse(few).replace("**", "^")
    width = count[1] if isinstance(count[1], int) else "座標の数"
    text = (
        f"{value_text(few, count)} は、1 件に 1 つの点だけの値です。このままだ"
        f"と、全ての件の点を集めた 1 つの形として、{node.func.id} で比べます。"
        f"件ごとに比べるなら、{name} を reshape({name}, -1, 1, {width}) と書き"
        "ます。"
    )

    return text


def heavy_text(shapes: Shapes, node: ast.Call) -> str:
    """
    件ごとの距離の表が大きくなる dist の, メモリの確認の文を返す関数

    chamfer は一番近い点だけを使って計算するので, 点が多くても大きくならない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        dist か chamfer の呼び出し

    Returns
    ----------
    text: str
        確認の文 (大きくならないか, 大きさが分からなければ空)
    """
    table: Sizes = shapes.tree(node) if node.func.id == "dist" else None
    if not table or not is_rows(table[0]):
        return ""
    counts: list[Optional[Size]] = [ITEMS, *table[1:]]
    if not all(isinstance(count, int) for count in counts):
        return ""
    size = math.prod(counts) * PAIR_BYTES
    if size < HEAVY_BYTES:
        return ""
    text = (
        f"dist は、件ごとに、点どうしの距離を全て並べた表を作ります。1 回の更新"
        f"に {ITEMS} 件を使うと、この表だけで約 {size / 10 ** 9:.1f} GB のメモ"
        "リが要ります。足りなければ、データの分析の「点の数の統一」で点を減らす"
        "か、学習の設定の data.batch_size を小さくしてください。一番近い点だけを"
        "比べるなら、chamfer は少ないメモリで計算できます。"
    )

    return text
