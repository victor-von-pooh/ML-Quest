# 役割「式で組み立てる」の課題で, ロボットの実演の操作をまねる学習を見分け, 最後の
# エポックの重みを残すように決める部分. 検証の loss は, 1 歩ごとの操作が実演とどれだ
# け近いかだけを測る. 続けて動かしたときのずれの積み重なりは表さないので, 検証の
# loss が最小のエポック (ベストモデル) は, 動かしたときの成功率が低いことが多い
import ast
from typing import Collection

from ml_quest.compose_lines import Reading
from ml_quest.compose_moments import (
    every_part, learned_names, limits_of, names_in, sides_of
)
from ml_quest.compose_role import (
    data_columns, data_traits, file_columns, used_data
)
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import DRAWS, parse_formula
from ml_quest.problem import action_columns, demonstrations_of

# 2 つの値の違いを, 1 つの数にする関数
COMPARED = ("mse", "mae", "huber", "ce", "bce", "kl")

# config の trainer に足す行
LAST_LINES = '''\
  # 実演の操作をまねる学習では, 検証の loss が最小のエポック (ベストモデル) より,
  # 最後のエポックの方が, 続けて動かしたときの成功率が高いことが多い. そのため, ベ
  # ストモデルを選ばずに, 最後のエポックの重みを残す
  select_best: false
'''

# 学習を起動する画面が, エポック数の欄の下に出す説明. 行の終わりの \ は, 空白を入れ
# ずに次の行へ続ける印
LAST_HINT = r'''実演の操作をまねる学習なので、最後のエポックの重みを残します。\
      検証の loss が最小のエポックより、続けて動かしたときの成功率が高いことが多い\
      ためです。'''

# README の「直すときに変える所」の行
LAST_CHANGE = (
    "- 残す重み: `trainer.select_best`. 実演の操作をまねる学習では, 検証の loss "
    "が最小のエポックより, 最後のエポックの方が, 続けて動かしたときの成功率が高い"
    "ことが多いので, false (最後のエポック) にしてある. 検証の loss は 1 歩ごとの"
    "操作の差だけを測り, 続けて動かしたときのずれの積み重なりを表さないため. 検証の"
    " loss が最小のエポックを残すなら true にする"
)


def keeps_last(problem: dict, reading: Reading) -> bool:
    """
    検証の loss で選ばずに, 最後のエポックの重みを残す課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    last: bool
        入れた実演の記録の操作をまねる課題なら True. 時点を選ぶ値を書いた課題と, 式
        ごとに動かすものを分けた課題と, 守る条件のある課題は, ML-Found が書いた行か
        ら決めるので False
    """
    if reading.best is not None or limits_of(reading) or any(
        item.get("moves") for item in reading.terms.values()
    ):
        return False
    last = imitates(reading, used_data(problem, reading),
                    action_names(problem))

    return last


def action_names(problem: dict) -> set[str]:
    """
    入れたロボットの実演の記録の, 操作の式での名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: set[str]
        操作の列の名前と, 操作の列をまとめた名前 (実演の記録を入れていなければ空)
    """
    actions = {*action_columns(demonstrations_of(problem))}
    columns = {**data_columns(problem), **file_columns(problem)}
    names = {name for name, column in columns.items() if column in actions}
    names |= {name for name, trait in data_traits(problem).items()
              if actions & {*trait.get("columns", ())}}

    return names


def imitates(
    reading: Reading, data: Collection[str], actions: Collection[str]
) -> bool:
    """
    学習中のモデルが見たものから出した値を, 記録した操作に近づける式があるかを返す
    関数

    次の状態を当てる式 (世界モデル) と, 操作の良さを当てる式では, 操作はモデルに渡す
    だけで, 比べる相手ではない. 操作から操作を作り直す式と, 動いた後の状態から操作を
    当てる式は, 続けて動かすモデルではないので, まねる式に数えない

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Collection[str]
        式で使うデータの名前 (前後の行の値に付けた名前も含む)
    actions: Collection[str]
        操作の名前

    Returns
    ----------
    found: bool
        あれば True
    """
    copied = {*actions, *(name for name, item in reading.rows.items()
                          if item["data"] in actions)}
    if not copied & {*data}:
        return False
    after = {name for name, item in reading.rows.items()
             if name not in copied and min(item["offsets"]) > 0}
    following = {name for name in after
                 if reading.rows[name]["offsets"] == [1]}
    book = Book(reading.models, reading.values, reading.loops)
    learned = learned_names(reading, book)
    nodes = [
        node for item in reading.terms.values()
        for part in every_part(
            parse_formula(item["formula"], reading.models), book
        ) for node in ast.walk(part)
    ]
    for node in nodes:
        sides = [names_in(every_part(side, book)) for side in compared(node)]
        made = [names for names in sides if names & learned]
        if len(sides) != 2 or len(made) != 1:
            continue
        truth = sides[0] if made[0] is sides[1] else sides[1]
        # 操作に足したノイズを当てる式では, 比べる相手は乱数だけなので, モデルに渡す
        # 値から, 何を作るモデルかを見る
        aimed = truth if truth & {*data} or not truth & {*DRAWS} else made[0]
        if aimed & copied and not aimed & after and not (
            made[0] & following
        ) and made[0] & {*data} - copied:
            return True

    return False


def compared(node: ast.AST) -> list[ast.expr]:
    """
    差か, 2 つの値の違いの大きさを計算する式の, 比べる両側を返す関数

    Parameters
    ----------
    node: ast.AST
        式の構文木

    Returns
    ----------
    sides: list[ast.expr]
        両側の式 (比べる式でなければ空)
    """
    if isinstance(node, ast.Call) and node.func.id in COMPARED:
        sides = [*node.args[:2]]
    elif isinstance(node, ast.BinOp):
        sides = sides_of(node)
    else:
        sides = []

    return sides
