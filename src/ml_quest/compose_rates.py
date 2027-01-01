# 役割「式で組み立てる」の課題の, モデルの学習率を決める部分. 数の並びを受け取って
# 数の並びを出すモデルが, 正解に近づくだけの課題と, 方程式と守る条件だけから解を求
# める課題では, 0.001 だと, 決めた長さの学習の間に誤差が下がりきらない. ほかの課題
# には, 大きくすると誤差が大きくなるもの (競い合う 2 つのモデル, 求める値のある方程
# 式, 形や画像を畳み込みで出すモデルなど) があるので, 0.001 のままにする
import ast
from string import Template
from typing import Any, Mapping, NamedTuple, Optional

from ml_quest.compose_lines import Reading
from ml_quest.compose_moments import (
    every_part, learned_names, names_in, sides_of
)
from ml_quest.compose_pooled import is_call
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import parse_formula, relation_of

# モデルの学習率の初めの値
MODEL_RATE = 0.001


class Guide(NamedTuple):
    # 学習率と, その学習率のままでよい全結合の層の幅の上限
    rate: float
    width: int


class RateLines(NamedTuple):
    # config に書く学習率と, その注釈と, 下げるときの目安の行
    rate: float
    note: str
    guide: str


# 数の並びだけを扱うモデルの学習率. もっと広いモデルでは, 学習のコードが, 幅に反比
# 例して MODEL_RATE まで下げる. 学習用の件数が少ないと, 0.01 では早いうちに学習用の
# 件に合わせすぎて, 0.001 より誤差が大きくなる課題 (手書きの数字を見分ける, 何桁も
# 違う値を求める) があったので, MANY 件以上のときだけ大きくする
MANY = 10_000
NUMBERS_GUIDE = Guide(0.003, 200)
MANY_GUIDE = Guide(0.01, 64)

# 方程式と守る条件だけから解を求めるモデルの学習率. 幅 256 の 6 層のモデルでは, 0.001
# より誤差が大きくなる課題 (境目が動く Allen-Cahn 方程式) があったので, 初めの幅のま
# まのモデルだけで大きくする
SOLVED_GUIDE = Guide(0.003, 64)

# 位置の軸を持たない, 数の並びとして計算するものの種類
FLAT_KINDS = ("vector", "coordinate")

# 2 つの値の違いを 1 つの数にする関数と, 書いた違いを 1 つの数にまとめる関数
COMPARED = ("mse", "mae", "huber", "ce", "bce")
POOLED = ("mean", "sum")

# 微分と, 引いた番号の良し悪しで学ぶ課題と勾配を止めた値に近づける課題で使う関数
SLOPE, HELD = "d", {"pick", "stop"}

# config に書く, 学習率の注釈と, 下げるときの目安
RATE_LINES = Template('''\
    # 数の並びを受け取って出すモデルが, 正解に近づくだけの課題${many}なので, ほか
    # の課題の 0.001 より大きくしてある
''')
SOLVED_LINES = '''\
    # 方程式と守る条件だけから解を求める課題なので, ほかの課題の 0.001 より大きくし
    # てある
'''
MANY_TEXT = f" (学習用が {MANY:,} 件以上)"
GUIDE_LINES = Template('''\
# 上の lr が rate_guide の lr と同じなら, 学習の始めに, モデルに合わせて下げる. 全結
# 合の層の幅が width より広ければ, 幅に反比例して least まで下げ, 畳み込みや正規化な
# どの層を足してあれば, least にする. 自分で決めた lr は下げない. この lr のまま広い
# モデルを学習するなら, least を lr と同じ値にする
rate_guide:
  lr: $rate
  width: $width
  least: $least
${waves}  used_for: $used

''')
WAVE_LINES = '''\
  # sin で計算する層があっても下げない
  sin: true
'''

# 学習率の目安をどの課題に使うかの, 学習の記録に出す言い方
MANY_USE = f"学習用が {MANY:,} 件以上の課題"
FEWER_USE = f"学習用が {MANY:,} 件より少ない課題"
UNKNOWN_USE = "学習用の件数が分からない課題"
FREE_USE = "データを使わない課題"
SOLVED_USE = "方程式と守る条件だけから解を求める課題"

# モデルに合わせて学習率を下げる, 学習のコードの関数
RATE_PART = '''

def fit_rate(cfg: Any, diff: dict, networks: dict) -> str:
    """
    学習率が目安のままなら, 組み立てたモデルに合わせて下げる関数

    広いモデルほど, 学習率が小さい方が誤差が小さくなる. 学習率は全てのモデルで 1 つ
    なので, 一番広い層に合わせる. 自分で決めた学習率は変えない

    Parameters
    ----------
    cfg: Any
        config (optimizer.params.lr を書き替える)
    diff: dict
        config の基準から変えた値 (下げた値を書き足す)
    networks: dict
        名前からモデル

    Returns
    ----------
    note: str
        使う学習率と, そう決めた理由
    """
    key, guide = "optimizer.params.lr", cfg.get("rate_guide")
    rate = OmegaConf.select(cfg, key)
    if not guide or rate != guide.lr or key in diff:
        return f"学習率は、自分で決めた {rate:g} のままです。"
    if cfg.optimizer.name != "Adam":
        return (f"学習率は {rate:g} です。最適化の方法を {cfg.optimizer.name} に変え"
                "てあるので、モデルに合わせて下げません。")

    # 重みのある層と, sin の活性化関数 (sin で下げない課題では見ない). 受け取る数や出
    # す数が多いだけの層の幅は, 狭い方の数で測る
    layers = [(name, part) for name, network in networks.items()
              for part in network.modules()
              if any(True for _ in part.parameters(recurse=False))
              or type(part).__name__ == "Sine" and not guide.get("sin")]
    other = next(((name, type(part).__name__) for name, part in layers
                  if not isinstance(part, torch.nn.Linear)), None)
    if other:
        lowered = float(guide.least)
        reason = f"モデル {other[0]} に全結合でない部品 ({other[1]}) がある"
    else:
        width, name = max(((min(part.weight.shape), name)
                           for name, part in layers), default=(0, ""))
        lowered = max(rate * guide.width / max(width, guide.width),
                      float(guide.least))
        reason = f"モデル {name} の一番広い層の幅が {width} と広い"

    # 桁の多い数にならないように, 2 桁に丸める
    lowered = float(f"{lowered:.2g}")
    if lowered >= rate:
        return (f"学習率は {rate:g} です。{guide.used_for}で、数の並びだけを扱うモ"
                "デルを学ぶときの目安です。")
    OmegaConf.update(cfg, key, lowered)
    diff[key] = {"default": rate, "experiment": lowered}
    note = f"学習率は {lowered:g} です。{reason}ので、{rate:g} から下げました。"

    return note
'''

# 学習率を下げる行と, 使う学習率を記録に残す行
RATE_STEP = "    rate_note = fit_rate(cfg, diff, networks)"
RATE_NOTE = "    experiment.logger.info(rate_note)\n"

# README の「直すときに変える所」の, 学習率の行の続き
RATE_CHANGE = (
    ". 初めの値のままなら, 広くしたモデルと, 畳み込みなどの層を足したモデルでは, 学"
    "習の始めに `rate_guide` に合わせて下げる. 使った値と理由は, 学習の記録に出る. "
    "自分で決めた値は下げない"
)


def numbers_guide(count: Optional[int]) -> Guide:
    """
    数の並びだけを扱うモデルの, 学習率の目安を返す関数

    Parameters
    ----------
    count: Optional[int]
        学習用の件数 (データを使わないか, 件数が分からなければ None)

    Returns
    ----------
    guide: Guide
        学習率と, その学習率のままでよい幅
    """
    guide = NUMBERS_GUIDE if (count or 0) < MANY else MANY_GUIDE

    return guide


def rate_lines(
    count: Optional[int], used: bool, solved: bool
) -> RateLines:
    """
    config に書く学習率と, その注釈と, 下げるときの目安の行を返す関数

    Parameters
    ----------
    count: Optional[int]
        学習用の件数 (分からなければ None)
    used: bool
        データを使うか
    solved: bool
        方程式と守る条件だけから解を求める課題 (solves_laws) か

    Returns
    ----------
    lines: RateLines
        optimizer の lr と, その上に書く注釈と, rate_guide の行
    """
    guide = SOLVED_GUIDE if solved else numbers_guide(
        count if used else None
    )
    use = SOLVED_USE if solved else FREE_USE if not used else (
        UNKNOWN_USE if count is None
        else MANY_USE if guide == MANY_GUIDE else FEWER_USE
    )
    lines = RateLines(
        guide.rate,
        SOLVED_LINES if solved else RATE_LINES.substitute(
            many=MANY_TEXT if guide == MANY_GUIDE else ""
        ),
        GUIDE_LINES.substitute(rate=guide.rate, width=guide.width,
                               least=MODEL_RATE, used=use,
                               waves=WAVE_LINES if solved else "")
    )

    return lines


def learns_numbers(
    reading: Reading, rows: Mapping[str, Mapping],
    shapes: Mapping[str, Optional[list]], kind: str
) -> bool:
    """
    数の並びを受け取って出すモデルが, 正解に近づくだけの課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    rows: Mapping[str, Mapping]
        config の networks
    shapes: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (分からなければ None)
    kind: str
        1 件の中身の種類

    Returns
    ----------
    plain: bool
        モデルが全て, 始めから学習する全結合のモデルで, 小さくする式が全て, モデルの
        出した値と, モデルを使わない値との違いなら True. 求める値のある課題, 微分を使
        う課題, 式ごとに動かすものを分けた課題, 繰り返しの中のモデルを学ぶ課題と, グラ
        フの課題は, 当てはまらない
    """
    if kind == "graph" or not learns_alone(reading, rows, shapes):
        return False
    book = Book(reading.models, reading.values, reading.loops)
    learned = learned_names(reading, book)
    plain = all(
        names & learned
        and not names & {SLOPE, *HELD, *book.owners}
        and is_gap(tree, book, learned)
        for tree, names in read_terms(reading, book)
    )

    return plain


def solves_laws(
    reading: Reading, rows: Mapping[str, Mapping], used: bool
) -> bool:
    """
    方程式と守る条件だけから, 解をモデルで求める課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    rows: Mapping[str, Mapping]
        config の networks
    used: bool
        データを使うか

    Returns
    ----------
    solved: bool
        モデルが全て, 始めから学習する全結合のモデルで, 書いた行が全て = の条件で, そ
        のどれかがモデルの微分を使うなら True. 小さくする式か不等号の条件もある課題
        と, 求める値のある課題と, データを使う課題は, 当てはまらない
    """
    if used or not learns_alone(reading, rows, {}, waves=True):
        return False
    book = Book(reading.models, reading.values, reading.loops)
    terms = read_terms(reading, book)
    solved = all(
        relation_of(tree) == "==" and not names & {*HELD, *book.owners}
        for tree, names in terms
    ) and any(SLOPE in names for _, names in terms)

    return solved


def learns_alone(
    reading: Reading, rows: Mapping[str, Mapping],
    shapes: Mapping[str, Optional[list]], waves: bool = False
) -> bool:
    """
    学ぶものが, 始めから学習する, 数の並びだけを扱うモデルだけかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    rows: Mapping[str, Mapping]
        config の networks
    shapes: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (分からなければ None)
    waves: bool = False
        sin で計算するモデルも含めるか

    Returns
    ----------
    alone: bool
        当てはまれば True. 式ごとに動かすものを分けた課題と, 学習しないモデルや, ほ
        かのモデルを追うモデルのある課題は, 当てはまらない
    """
    alone = bool(rows and reading.terms) and not (
        reading.unknowns or reading.law
        or any("moves" in item for item in reading.terms.values())
        or any(item.get(key) for item in reading.models.values()
               for key in ("frozen", "follows", "of"))
    ) and all(is_flat(row, shapes, waves) for row in rows.values())

    return alone


def read_terms(
    reading: Reading, book: Book
) -> list[tuple[ast.expr, set[str]]]:
    """
    小さくする式と守る条件の, 構文木と, 使う名前を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    terms: list[tuple[ast.expr, set[str]]]
        行ごとの構文木と, 途中の量をたどって使う, 値と関数の名前
    """
    trees = [parse_formula(item["formula"], reading.models)
             for item in reading.terms.values()]
    terms = [(tree, names_in(every_part(tree, book))) for tree in trees]

    return terms


def is_flat(
    row: Mapping[str, Any], shapes: Mapping[str, Optional[list]],
    waves: bool = False
) -> bool:
    """
    始めから学習する, 数の並びだけを受け取って出すモデルかを返す関数

    Parameters
    ----------
    row: Mapping[str, Any]
        config の networks の 1 つ
    shapes: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (分からなければ None)
    waves: bool = False
        値が何度も上下する座標を受け取るモデルも含めるか (sin で計算し, 方程式を解く
        課題のほかでは, 大きい学習率で誤差が大きくなる)

    Returns
    ----------
    flat: bool
        当てはまれば True. 学習済みのモデルと, 学習した重みを読むモデルと, 形が分からない
        ものがあるモデルは False
    """
    if "inputs" not in row or "weights" in row:
        return False
    known = {name: shape for name, shape in shapes.items()
             if shape is not None}
    flat = all(
        "formula" not in port and (waves or "cycles" not in port) and (
            port["kind"] in FLAT_KINDS if "kind" in port else len(
                port.get("shape", known.get(port.get("data"), [0, 0]))
            ) < 2
        ) for part in ("inputs", "outputs") for port in row[part].values()
    )

    return flat


def is_gap(
    tree: ast.expr, book: Book, learned: set[str], pooled: bool = False
) -> bool:
    """
    モデルの出した値と, 学習するモデルを使わない値との, 違いの大きさかを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木 (学習するモデルを使うもの)
    book: Book
        途中の量と繰り返しの式
    learned: set[str]
        学習するモデルと, その出力の名前
    pooled: bool = False
        まとめる関数の中か (中なら, 差の 2 乗か絶対値が, 違いの大きさになる)

    Returns
    ----------
    gap: bool
        違いの大きさか, 違いの大きさを足した式か, それに, 学習するモデルを使わない
        値を掛けるか足した式なら True
    """
    if isinstance(tree, ast.Name) and tree.id in book.rows:
        return is_gap(book.rows[tree.id], book, learned, pooled)
    name = tree.func.id if isinstance(tree, ast.Call) else None
    if name in POOLED:
        return is_gap(tree.args[0], book, learned, True)
    if name in COMPARED:
        return is_one_sided(tree.args[:2], book, learned)
    if pooled and (name == "abs" or is_square(tree)):
        inner = tree.args[0] if name else tree.left
        inner = inner.args[0] if not name and is_call(inner, "abs") else inner
        while isinstance(inner, ast.Name) and inner.id in book.rows:
            inner = book.rows[inner.id]
        return is_one_sided(sides_of(inner), book, learned)
    if not isinstance(tree, ast.BinOp):
        return False

    # 足した式は, 学習するモデルを使う全ての部分を見る. 掛けた式と割った式では, 学
    # 習するモデルを使うのが, 違いの大きさの方だけ
    parts = [part for part in (tree.left, tree.right)
             if has_learned(part, book, learned)]
    gap = isinstance(tree.op, ast.Add) or len(parts) == 1 and (
        isinstance(tree.op, ast.Mult)
        or isinstance(tree.op, ast.Div) and parts[0] is tree.left
    )
    gap = gap and all(is_gap(part, book, learned, pooled) for part in parts)

    return gap


def is_square(tree: ast.expr) -> bool:
    """
    2 乗の式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    square: bool
        右肩の数が 2 なら True
    """
    square = isinstance(tree, ast.BinOp) and (
        isinstance(tree.op, ast.Pow)
    ) and isinstance(tree.right, ast.Constant) and tree.right.value == 2

    return square


def is_one_sided(
    sides: list[ast.expr], book: Book, learned: set[str]
) -> bool:
    """
    比べる 2 つのうち, 1 つだけが学習するモデルを使うかを返す関数

    Parameters
    ----------
    sides: list[ast.expr]
        比べる両側の式
    book: Book
        途中の量と繰り返しの式
    learned: set[str]
        学習するモデルと, その出力の名前

    Returns
    ----------
    one: bool
        1 つだけなら True (両側が無いときと, 両側とも使うときは False)
    """
    one = len(sides) == 2 and sum(
        has_learned(side, book, learned) for side in sides
    ) == 1

    return one


def has_learned(tree: ast.expr, book: Book, learned: set[str]) -> bool:
    """
    式の計算に, 学習するモデルが要るかを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式
    learned: set[str]
        学習するモデルと, その出力の名前

    Returns
    ----------
    used: bool
        途中の量をたどって, 1 つでも使えば True
    """
    used = bool(names_in(every_part(tree, book)) & learned)

    return used
