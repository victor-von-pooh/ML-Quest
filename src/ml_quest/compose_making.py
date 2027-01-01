# 役割「式で組み立てる」の課題が, 学習したモデルで, 乱数から新しいものを作る課題か
# を見分ける部分 (拡散, flow matching, GAN, VAE, 伏せた所を順に埋めて作る並びな
# ど). 学習が短いと形になる前に終わるので, 書き出す学習を長くする
import ast
from typing import Iterable, Iterator, NamedTuple, Optional

from ml_quest.compose_draws import Draws, draws_directly
from ml_quest.compose_lines import Reading
from ml_quest.compose_takes import SHAPED
from ml_quest.formula_book import STEP, Loop
from ml_quest.formula_syntax import DRAWS, constant_number, parse_formula

# 渡した値を並べるだけで, 乱数をそのまま残す関数
JOINING = ("cat", "stack", "reshape")


class Call(NamedTuple):
    # モデルを使う 1 か所. model は学習するモデルの名前, inputs は渡す値の式, loop
    # は式を書いた繰り返し (繰り返しの次の式でなければ None)
    model: str
    inputs: list[ast.expr]
    loop: Optional[Loop]


def makes_new(reading: Reading) -> bool:
    """
    学習したモデルで, 乱数から新しいものを作る課題かを返す関数

    次の 2 つを満たす課題とする
    - 小さくする式で, 学習するモデルが, 乱数の入った値を受け取る
    - 学習の後に使う値で, 同じモデルが, 引いたままの乱数か, 乱数を使いながら 1 回
      ずつ作っていく値を受け取る

    雑音を足したデータで学ぶだけの課題と, 式で作ったデータで学ぶ課題は, 使うときに
    は乱数から作らない. 動かし方を学ぶ課題は, 始めの状態を乱数で選んでも, 小さく
    する式の繰り返しの中でモデルを使う. どれも含めない

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    making: bool
        乱数から作る課題なら True
    """
    if not reading.models or not reading.uses:
        return False
    draws = Draws(reading, {})
    terms, uses = (
        [parse_formula(item["formula"], reading.models, mixed=True)
         for item in rows.values()] for rows in (reading.terms, reading.uses)
    )
    taught = [*calls_in(draws, terms)]
    fed = {call.model for call in taught
           if any(draws.sources(value) for value in call.inputs)}
    fed -= {call.model for call in taught if call.loop is not None}
    making = any(
        is_built(draws, call) if call.loop is not None else any(
            is_fresh(draws, value, terms, call.model) for value in call.inputs
        )
        for call in calls_in(draws, uses) if call.model in fed
    )

    return making


def calls_in(draws: Draws, trees: Iterable[ast.expr]) -> Iterator[Call]:
    """
    式がモデルを使う所を, 途中の量と繰り返しをたどって全て返す関数

    Parameters
    ----------
    draws: Draws
        名前から式をたどるもの
    trees: Iterable[ast.expr]
        式の構文木

    Yields
    ----------
    call: Call
        モデルを使う 1 か所
    """
    book, seen = draws.book, set()
    rest: list[tuple[ast.expr, Optional[Loop]]] = [
        (tree, None) for tree in trees
    ]
    while rest:
        tree, loop = rest.pop()
        heads = {id(node.func) for node in ast.walk(tree)
                 if isinstance(node, ast.Call)}
        for node in ast.walk(tree):
            called = isinstance(node, ast.Call)
            name = node.func.id if called else getattr(node, "id", "")
            if not name or id(node) in heads:
                continue
            model = book.outputs.get(name, name)
            if model in book.models:
                # 括弧なしで書いたモデルは, 行に書いた入力を受け取る
                inputs = [*node.args, *(item.value for item in node.keywords)
                          ] if called else [ast.Name(value)
                                            for value in book.models[model]]
                yield Call(trained_name(draws.reading, model), inputs, loop)
            elif (name, loop) not in seen and name in draws.rows:
                seen.add((name, loop))
                owner = book.owners.get(name)
                *first, last = draws.rows[name]
                rest += [(row, loop) for row in first]
                rest.append((last, owner or loop))


def trained_name(reading: Reading, name: str) -> str:
    """
    重みの平均を取るモデルなら, 追いかける相手の, 学習するモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    name: str
        学習するモデルの名前
    """
    name = (reading.models[name] or {}).get("follows") or name

    return name


def is_built(draws: Draws, call: Call) -> bool:
    """
    繰り返しの中のモデルが, 乱数から 1 回ずつ作っていく値を受け取るかを返す関数

    乱数は, 始めの値にあっても (拡散), 次の値の式だけにあってもよい (伏せた所を順
    に埋める課題). 何回目かを使わない繰り返しは, 動かし方を試す課題とみなす

    Parameters
    ----------
    draws: Draws
        名前から式をたどるもの
    call: Call
        繰り返しの中でモデルを使う所

    Returns
    ----------
    built: bool
        作っていく値なら True
    """
    states = {
        name for name in call.loop.starts
        if STEP in draws.used(call.loop.nexts[name]) and any(
            draws.sources(tree) for tree in draws.rows[name]
        )
    }
    built = any(draws.used(value) & states for value in call.inputs)

    return built


def is_fresh(
    draws: Draws, tree: ast.expr, terms: Iterable[ast.expr], model: str
) -> bool:
    """
    モデルに渡す値が, そのモデルに渡すためだけに引いた乱数かを返す関数

    小さくする式のほかの所でも使う乱数は, 答えの決まった問いの入力データ (正解を計算する
    値や, 教師のモデルにも渡す値) なので, 新しいものを作る種ではない

    Parameters
    ----------
    draws: Draws
        名前から式をたどるもの
    tree: ast.expr
        渡す値の式
    terms: Iterable[ast.expr]
        小さくする式の構文木
    model: str
        渡すモデルの名前

    Returns
    ----------
    fresh: bool
        引いたままの乱数 (数を掛けたもの, 条件の値と並べたものも) なら True
    """
    if isinstance(tree, ast.Name) and tree.id in draws.reading.values:
        fresh = is_fresh(draws, draws.book.rows[tree.id], terms, model) and (
            not is_shared(draws, tree.id, terms, model)
        )
    elif isinstance(tree, ast.BinOp) and isinstance(
        tree.op, (ast.Mult, ast.Div)
    ):
        sides = (tree.left, tree.right)
        fresh = any(
            is_fresh(draws, side, terms, model)
            and constant_number(other) is not None
            for side, other in (sides, sides[::-1])
        )
    elif isinstance(tree, ast.Call):
        fresh = tree.func.id in DRAWS or tree.func.id in JOINING and any(
            is_fresh(draws, item, terms, model) for item in tree.args
        )
    else:
        fresh = False

    return fresh


def is_shared(
    draws: Draws, name: str, terms: Iterable[ast.expr], model: str
) -> bool:
    """
    乱数の名前を, 小さくする式の中で, モデルに渡すほかにも使うかを返す関数

    Parameters
    ----------
    draws: Draws
        名前から式をたどるもの
    name: str
        乱数の名前
    terms: Iterable[ast.expr]
        小さくする式の構文木
    model: str
        渡すモデルの名前

    Returns
    ----------
    shared: bool
        ほかにも使うなら True (形だけを使う noise(z) は数えない)
    """
    reached = {row for tree in terms for row in draws.used(tree)}
    trees = [*terms, *(tree for row in reached
                       for tree in draws.rows.get(row, []))]
    shared = False
    for tree in trees:
        # モデルに渡す式と, 形だけを使う式の中は数えない
        inside = {
            id(child) for node in ast.walk(tree) if isinstance(node, ast.Call)
            and node.func.id in (model, *SHAPED) for child in ast.walk(node)
        }
        shared = shared or any(
            isinstance(node, ast.Name) and node.id == name
            and id(node) not in inside for node in ast.walk(tree)
        )

    return shared
