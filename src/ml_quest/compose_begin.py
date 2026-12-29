# 役割「式で組み立てる」の, 求める値の始めの値と最良の値に, 入れたデータから計算し
# た値を書いたときの直し方. ML-Found は, この 2 つの式をデータを読む前に計算する.
# 決まった形から始める書き方は compose_settled.py が受け取る
import ast
import re
from typing import Iterable, Mapping, Optional

from ml_quest.compose_lines import (
    STARTS_PIECE, Reading, plain_line, row_of, split_head, split_outside
)
from ml_quest.compose_settled import inner_rows, read_trees
from ml_quest.compose_shapes import REDUCED
from ml_quest.formula_book import PROGRESS, draws_any
from ml_quest.formula_syntax import formula_names

# 始めの値の書き方
START_PIECE = re.compile(r"(?:始め|初め|最初|はじめ)(?:は|の値は)?\s*.+")


def given_reason(
    reading: Reading, name: str, text: str, data: Iterable[str], label: str
) -> tuple[str, str]:
    """
    データから計算した値を始めの値か最良の値に書いた行の, 理由と直し方を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        求める値か, 確認に使う値の名前
    text: str
        始めの値か最良の値の式
    data: Iterable[str]
        データの名前
    label: str
        式の呼び名. 始めの値か最良の値

    Returns
    ----------
    reason: tuple[str, str]
        直す所の文と, 直した 2 行の例 (例を作れなければ空). データのほかに, 求める
        値, モデル, 範囲から引く座標, 乱数を使う式なら, どちらも空
    """
    rows = every_row(reading)
    tree = read_trees(reading, {"": text}).get("")
    if tree is None:
        return "", ""

    # 「x + 0.1 * normal(3)」の乱数は, 差の始めの値に残せる. 乱数の大きさもデータ
    # から決める式では, 差の始めの値も計算できない
    given = {*data, *reading.rows}
    tree, drawn = split_draws(tree)
    begin = "0" if drawn is None else written(drawn)
    if drawn is not None and not given.isdisjoint(
        name for row in (drawn, *(
            rows[row] for name in formula_names(drawn)
            for row in inner_rows(rows, name)
        )) for name in formula_names(row)
    ):
        return "", ""
    inner = inner_rows({**rows, "": tree}, "")
    found = [{**rows, "": tree}[row] for row in inner]
    names = {node.id for item in found for node in ast.walk(item)
             if isinstance(node, ast.Name)}
    changing = {*reading.unknowns, *reading.models, *reading.places,
                *reading.sequences, *reading.broken, PROGRESS}

    # 式に書いた名前のうち, データから計算するもの
    used = next((item for item in formula_names(tree)
                 if item in given or given & {
                     part for row in inner_rows(rows, item)
                     for part in formula_names(rows[row])
                 }), "")
    if not used or names & changing or draws_any(found):
        return "", ""
    kind = "入れたデータの値" if used in given else "データから計算する値"
    reason = (
        f"{used} は、{kind}なので使えません。{label}は、データを読む前に決めるた"
        "めです。"
    )
    unknown = reading.unknowns.get(name, {})
    if label != "始めの値" or unknown.get("log") or (
        is_pooled(tree, rows, given)
    ):
        return (
            f"{reason}先に計算して、「{'始め' if label == '始めの値' else '最良'}"
            " 2.5」のように数で書いてください。"
        ), ""
    limits = [f"「{name}の{word}: {name} {sign} {unknown[key]}」"
              for key, word, sign in (("low", "下限", ">="),
                                      ("high", "上限", "<="))
              if key in unknown]
    base = f"{used} " if isinstance(tree, ast.Name) else "この値"
    first, same = (" 0 ", base) if begin == "0" else (
        "乱数", f"{base}に乱数を足した値"
    )
    reason += (
        f"{base}との差を{first}から求めると、{same}から始めたのと同じになります。"
    ) + (
        f"{name} の範囲は、「小さくするものと、守る条件」に{'と'.join(limits)}を"
        "書いて守らせてください。" if limits else ""
    )

    return reason, shifted_rows(reading, name, tree, begin)


def split_draws(tree: ast.expr) -> tuple[ast.expr, Optional[ast.expr]]:
    """
    始めの値の式を, 乱数でない部分と, 足した乱数に分ける関数

    Parameters
    ----------
    tree: ast.expr
        始めの値の式の構文木

    Returns
    ----------
    parts: tuple[ast.expr, Optional[ast.expr]]
        乱数でない部分と, 乱数の式の構文木 (足し算の片側だけが乱数の式でなけれ
        ば, 渡した構文木と None)
    """
    parts = tree, None
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Add):
        sides = [tree.left, tree.right]
        drawn = [side for side in sides if draws_any([side])]
        if len(drawn) == 1:
            sides.remove(drawn[0])
            parts = sides[0], drawn[0]

    return parts


def written(tree: ast.expr) -> str:
    """
    構文木を, 画面の書き方の式に戻す関数

    Parameters
    ----------
    tree: ast.expr
        構文木

    Returns
    ----------
    text: str
        式
    """
    text = ast.unparse(tree).replace("**", "^")

    return text


def every_row(reading: Reading) -> dict[str, ast.expr]:
    """
    途中の量と, 繰り返しで進める値の式を, 名前から引けるように集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    rows: dict[str, ast.expr]
        名前から式の構文木 (繰り返しの値は, 始めの値と次の値の式の組)
    """
    rows = read_trees(reading, reading.values)
    for name, item in reading.states.items():
        parts = read_trees(reading, {
            key: str(item[key]) for key in ("start", "next")
        })
        rows[name] = ast.Tuple([*parts.values()], ast.Load())

    return rows


def is_pooled(
    tree: ast.AST, rows: Mapping[str, ast.expr], given: Iterable[str],
    seen: tuple[str, ...] = ()
) -> bool:
    """
    データを全ての件でまとめた値だけを使う式かを返す関数

    平均や, 決まった番号の件だけの値は, 1 回に渡す件が変わると値も変わるので, 学習
    の間に計算し直す書き方に替えられない

    Parameters
    ----------
    tree: ast.AST
        式の構文木
    rows: Mapping[str, ast.expr]
        途中の量の名前から, 式の構文木
    given: Iterable[str]
        データの名前
    seen: tuple[str, ...] = ()
        たどっている途中の量の名前

    Returns
    ----------
    pooled: bool
        件ごとの値のまま使うデータが無ければ True
    """
    if isinstance(tree, ast.Name):
        inner = rows.get(tree.id)
        return tree.id not in given and (
            inner is None or tree.id in seen
            or is_pooled(inner, rows, given, (*seen, tree.id))
        )
    if isinstance(tree, ast.Call):
        dims = [item.value for item in tree.keywords if item.arg == "dim"]
        if tree.func.id in REDUCED and (
            not dims or ast.unparse(dims[0]) == "0"
        ):
            return True
    first = tree.slice if isinstance(tree, ast.Subscript) else None
    if isinstance(first, ast.Tuple) and first.elts:
        first = first.elts[0]
    if isinstance(first, (ast.Constant, ast.UnaryOp)):
        return True
    pooled = all(is_pooled(child, rows, given, seen)
                 for child in ast.iter_child_nodes(tree))

    return pooled


def shifted_rows(
    reading: Reading, name: str, tree: ast.expr, begin: str
) -> str:
    """
    求める値を, データから計算した値と差の和にした, 2 行の例を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        求める値の名前
    tree: ast.expr
        データから計算する値の式の構文木
    begin: str
        差の始めの値の式

    Returns
    ----------
    example: str
        「場所 = 直す前 + 場所の直し」と「場所の直し: 求める 121 x 2, 始め 0」の形
    """
    shift, base = f"{name}の直し", written(tree)
    if isinstance(tree, ast.Compare):
        base = f"({base})"
    _, line = reading.lines[("names", name)]
    _, sign, body = split_head(plain_line(line))
    items = re.sub(r"^求める\s*[,:]?\s*", "", body)
    unknown = reading.unknowns[name]
    pieces = [
        piece for piece in split_outside(items, ",")
        if STARTS_PIECE.fullmatch(piece) or not START_PIECE.fullmatch(piece)
    ]
    if "low" in unknown or "high" in unknown:
        pieces = [piece for piece in pieces
                  if not re.search(r"\.\.|以上|以下", piece)]
    body = f"求める {', '.join([*filter(None, pieces), f'始め {begin}'])}"

    return f"「{name} = {base} + {shift}」と「{row_of(shift, sign, body)}」"
