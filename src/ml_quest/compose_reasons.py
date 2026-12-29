# 役割「式で組み立てる」の, 学習の後に使う値のうち, 推論パッケージにならないものの
# 理由. 学習が終わってから気付くと, 使えるまでに学習をやり直すことになるので, 始め
# る前の確認と, 学習の終わりの表示の両方で伝える
import ast
from typing import Mapping, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import is_one_network
from ml_quest.compose_row_names import is_parted
from ml_quest.compose_shapes import OUTSIDE, Shapes, is_rows
from ml_quest.compose_uses import each_names, use_kinds
from ml_quest.compose_voxels import FIXED
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import DRAWS, parse_formula

# 値を見る場所
SEE = "値は、学習・評価の段階の結果で見てください。"

# 1 つに決まる値の理由と, 新しい行の答えも要るときの書き方
FIXED_REASON = f"学習で 1 つに決まるので、推論パッケージになりません。{SEE}"
MORE_HINT = ("新しい行の答えも推論の段階で要るなら、求めた値とデータの列から計算す"
             "る値も、1 行足してください。")


def unbundled_reasons(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> list[str]:
    """
    推論パッケージにならない使う値と, その理由の文を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)

    Returns
    ----------
    lines: list[str]
        理由ごとの文 (直す所が残る間, 計算だけの課題, 形から式を探す課題と, デー
        タを使わずに 1 つに決まる値では空)
    """
    if reading.faults or reading.calculated or reading.law is not None:
        return []
    kinds, book = use_kinds(reading, data), Shapes(reading, data).book
    settled = all(kind == FIXED for kind in kinds.values())
    fixed = FIXED_REASON + more_text(reading, data) if (
        settled and learns_from(reading, data)
    ) else ""
    told: dict[str, list[str]] = {}
    for name, kind in kinds.items():
        tree = parse_formula(reading.uses[name]["formula"], reading.models,
                             mixed=True)
        if kind == FIXED:
            reason = fixed
        elif reading.sequences:
            reason = ("長さの違う文を使う課題の値なので、まだ推論パッケージにで"
                      f"きません。{SEE}")
        elif kind:
            reason = ""
        else:
            reason = held_reason(reading, tree, book, {*data})
        if reason:
            told.setdefault(reason, []).append(f"「{name}」")
    lines = [f"{'と'.join(names)}は、{reason}"
             for reason, names in told.items()]

    return lines


def learns_from(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> bool:
    """
    小さくするものか守る条件の計算に, データを使う課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    learns: bool
        データを使うなら True
    """
    book = Shapes(reading, data).book
    learns = any(
        {*data} & used_names(
            parse_formula(item["formula"], reading.models, mixed=True), book
        ) for item in reading.terms.values()
    )

    return learns


def graph_reason(reading: Reading) -> str:
    """
    グラフのデータを使うのに, 計算し直せない値の理由を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    reason: str
        理由の文
    """
    if is_one_network(reading.graph):
        cause = "1 枚のグラフを分けずに使う課題の値なので"
    elif not is_parted(reading):
        cause = "全てのグラフをまとめて使う課題の値なので"
    else:
        cause = "1 行が頂点、辺、グラフのどれの値かが式から決まらないので"
    reason = f"{cause}、まだ推論パッケージにできません。{SEE}"

    return reason


def held_reason(
    reading: Reading, tree: ast.expr, book: Book, given: set[str]
) -> str:
    """
    データか乱数を使うのに, 計算し直せない値の理由を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        使う値の構文木
    book: Book
        途中の量と繰り返しの式
    given: set[str]
        データの名前

    Returns
    ----------
    reason: str
        理由と, あれば書き直し方の文
    """
    used = used_names(tree, book)
    tuned = [name for name, model in reading.models.items()
             if model.get("lora") and name in used]
    paired = [name for name in reading.unknowns
              if name in each_names(reading) & used]
    if tuned:
        reason = (f"既製のモデルに部品を足して調整した {tuned[0]} を使うので、ま"
                  f"だ推論パッケージにできません。{SEE}")
    elif paired:
        reason = (f"学習に使った件と 1 つずつ対応する {paired[0]} を使うので、推"
                  f"論パッケージになりません。{SEE}")
    elif reading.graph and used & given:
        reason = graph_reason(reading)
    elif used & given:
        reason = ("データと乱数の両方から計算するので、まだ推論パッケージにでき"
                  f"ません。{SEE}")
    else:
        # 引く数を書いた乱数の値は, 学習の終わりに 1 度だけ作った見本になる
        loops = {name: book.owners[name] for name in used & {*book.owners}}
        call = next((
            node for row in (
                tree, *(book.rows[name] for name in book.rows if name in used),
                *(loop.starts[name] for name, loop in loops.items())
            ) for node in ast.walk(row) if isinstance(node, ast.Call)
            and node.func.id in DRAWS and len(node.args) > 1
        ), None)
        drawn = "normal(件数, 4)" if call is None else (
            f"{call.func.id}(件数, {', '.join(map(ast.unparse, call.args[1:]))})"
        )
        reason = ("作る数が決まっているので、推論パッケージになりません。推論の段"
                  f"階で好きな数だけ作るなら、乱数を「{drawn}」のように書いてくだ"
                  "さい。")

    return reason


def more_text(reading: Reading, data: Mapping[str, Optional[list]]) -> str:
    """
    1 つに決まる値だけを書いた課題で, 新しい行の答えを足す書き方を伝える関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    text: str
        書き方の文と, 途中の量から作った例 (求めた値と列から 1 行ごとに計算する
        途中の量が無ければ空)
    """
    shapes, learned = Shapes(reading, data, OUTSIDE), {
        *reading.models, *(name for name in reading.unknowns
                           if name not in each_names(reading))
    }
    for name in reading.values:
        sizes = shapes.named(name)
        used = used_names(ast.Name(id=name), shapes.book)
        if sizes and is_rows(sizes[0]) and used & {*data} and used & learned:
            return f"{MORE_HINT}例: 「{name}の値: {name}」。"

    return ""
