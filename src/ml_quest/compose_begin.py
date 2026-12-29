# 役割「式で組み立てる」の, 求める値の始めの値に入れたデータを使える課題の決まりと,
# 使えないときの直し方. 値を直接求めるだけの課題では, 学習のコードがデータを全件そ
# のまま渡すので, 始めの値も, データと, データから計算する途中の量と繰り返しの値か
# ら計算できる. モデルを学習する課題では, 始めの値をデータを読む前に計算する. 決ま
# った形から始める書き方は compose_settled.py が受け取る
import ast
import re
from typing import Iterable, Mapping, Optional

from ml_quest.compose_lines import (
    STARTS_PIECE, Reading, plain_line, row_of, split_head, split_outside
)
from ml_quest.compose_settled import inner_rows, read_trees
from ml_quest.compose_shapes import REDUCED
from ml_quest.formula_book import PROGRESS, STEP, draws_any
from ml_quest.formula_syntax import DRAWS, formula_names

# 始めの値の書き方
START_PIECE = re.compile(r"(?:始め|初め|最初|はじめ)(?:は|の値は)?\s*.+")


def begins_from_data(reading: Reading) -> bool:
    """
    求める値の始めの値を, 入れたデータから計算できる課題かを返す関数

    値を直接求めるだけの課題では, 小さくする式が毎回全ての行を使うので, 始めの値
    も同じ全ての行から計算する. 学習用と検証用に分けるのは, モデルを学習する課題
    だけなので, 確かめに使う行の答えが始めの値に混ざることはない

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    able: bool
        モデルも, 形から探す式も無ければ True
    """
    able = not reading.networks and reading.law is None

    return able


def begun_names(reading: Reading) -> list[str]:
    """
    入れたデータと決まっている値だけから計算する, 途中の量と繰り返しの値を集める関
    数

    求める値の始めの値の式に, そのまま書ける

    Parameters
    ----------
    reading: Reading
        読んだ行 (値を直接求めるだけの課題)

    Returns
    ----------
    names: list[str]
        名前. 使う行に直す所がある値も含める (直す所は, その行で伝える)
    """
    rows = every_row(reading)
    names = [name for name in rows if not changing_part(reading, rows, name)]

    return names


def changing_part(
    reading: Reading, rows: Mapping[str, ast.expr], name: str
) -> str:
    """
    途中の量か繰り返しの値を, 学習の前に 1 つに決められない元を返す関数

    同じ回数の繰り返しは 1 つにまとまるが, 計算に使わない値は調べない. 記録を足し
    た道と, 求める値で進める道を, 同じ回数で書くことがあるため

    Parameters
    ----------
    reading: Reading
        読んだ行
    rows: Mapping[str, ast.expr]
        途中の量と繰り返しの値の名前から, 式の構文木
    name: str
        途中の量か, 繰り返しの値の名前

    Returns
    ----------
    part: str
        学習の間に変わる値の名前, 繰り返しの中でだけ決まる step, 引き直す乱数の
        関数の名前のどれか (1 つに決まるなら空)
    """
    found = [rows[row] for row in inner_rows(rows, name)]
    names = {item for tree in found for item in formula_names(tree)}
    moving = names & (changing_names(reading) - reading.broken)

    # 繰り返しの値の式の中では, step が決まっている
    outer = {row: rows[row] for row in rows if row in reading.values}
    looped = any(STEP in formula_names(outer[row])
                 for row in inner_rows(outer, name))
    if moving:
        part = min(moving)
    elif looped:
        part = STEP
    else:
        part = next((node.func.id for tree in found for node in ast.walk(tree)
                     if isinstance(node, ast.Call) and node.func.id in DRAWS),
                    "")

    return part


def changing_reason(reading: Reading, tree: ast.expr) -> str:
    """
    始めの値に使えない途中の量の, 理由を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (値を直接求めるだけの課題)
    tree: ast.expr
        始めの値の式の構文木

    Returns
    ----------
    reason: str
        直す所の文 (途中の量に使えないものが無ければ空)
    """
    rows = every_row(reading)
    parts = {name: changing_part(reading, rows, name)
             for name in formula_names(tree) if name in rows}
    name, part = next((item for item in parts.items() if item[1]), ("", ""))
    if not part:
        return ""
    if part == STEP:
        reason = (
            f"{name} は、今の回数の {STEP} を使うので、繰り返しの中でだけ計算す"
            "る値です。始めの値には使えません。"
        )
    elif part in DRAWS:
        reason = (
            f"{name} は、計算のたびに引き直す乱数を使うので、使えません。乱数を"
            "足すなら、「始め x + 0.1 * normal(3)」のように、始めの値の式に直接"
            "書いてください。"
        )
    else:
        reason = (
            f"{name} の計算には、学習の間に変わる {part} が要るので、使えませ"
            "ん。ここで使えるのは、決まっている値と、入れたデータと、それだけか"
            "ら計算する値です。"
        )

    return reason


def given_reason(
    reading: Reading, name: str, text: str, data: Iterable[str], label: str
) -> tuple[str, str]:
    """
    始めの値か最良の値に, 使えない値を書いた行の, 理由と直し方を返す関数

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
        直す所の文と, 直した 2 行の例 (例を作れなければ空). モデルを学習する課題
        の始めの値と, 最良の値では, 求める値, モデル, 範囲から引く座標を使う式な
        ら, どちらも空
    """
    rows = every_row(reading)
    tree = read_trees(reading, {"": text}).get("")
    if tree is None:
        return "", ""

    # データから計算できる課題で使えないのは, 学習の間に変わる値と, 引き直す乱数
    if label == "始めの値" and begins_from_data(reading):
        return changing_reason(reading, tree), ""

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

    # 式に書いた名前のうち, データから計算するもの
    used = next((item for item in formula_names(tree)
                 if item in given or given & {
                     part for row in inner_rows(rows, item)
                     for part in formula_names(rows[row])
                 }), "")
    if not used or names & changing_names(reading) or draws_any(found):
        return "", ""
    kind = "入れたデータの値" if used in given else "データから計算する値"
    reason = f"{used} は、{kind}なので使えません。" + (
        "モデルを学習する課題では、始めの値を、データを読む前に決めます。"
        if label == "始めの値" else ""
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


def changing_names(reading: Reading) -> set[str]:
    """
    学習の間に変わる値と, 直す所のある行の名前を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: set[str]
        求める値, モデル, 範囲から引く座標, 文, 学習の進み具合の名前
    """
    names = {*reading.unknowns, *reading.models, *reading.places,
             *reading.sequences, *reading.broken, PROGRESS}

    return names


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
    row = begun_row(reading, name, begin, shift)

    return f"「{name} = {base} + {shift}」と「{row}」"


def begun_row(
    reading: Reading, name: str, begin: str, shift: str = ""
) -> str:
    """
    求める値の行の, 始めの値を書き替える関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        求める値の名前
    begin: str
        新しい始めの値の式
    shift: str = ""
        代わりに求める差の名前. 渡すと, 差には当てはまらない範囲を除く

    Returns
    ----------
    row: str
        書き替えた行
    """
    _, line = reading.lines[("names", name)]
    _, sign, body = split_head(plain_line(line))
    items = re.sub(r"^求める\s*[,:]?\s*", "", body)
    pieces = [
        piece for piece in split_outside(items, ",")
        if STARTS_PIECE.fullmatch(piece) or not START_PIECE.fullmatch(piece)
    ]
    if shift and {"low", "high"} & {*reading.unknowns[name]}:
        pieces = [piece for piece in pieces
                  if not re.search(r"\.\.|以上|以下", piece)]
    body = f"求める {', '.join([*filter(None, pieces), f'始め {begin}'])}"
    row = row_of(shift or name, sign, body)

    return row
