# 役割「式で組み立てる」の課題に入れたロボットの実演の記録で, 深度のカメラの測れなかっ
# た所の扱いと縮め方を決める部分. 周りの値で埋めて平均した深度は, モデルが見る形とし
# ては読みやすくなるが, 正解や 3D の点にすると, 測っていない距離が混ざる
import ast
import copy
from typing import Iterable, Mapping

from ml_quest.compose_lines import Reading
from ml_quest.compose_motion_drafts import NEARNESS
from ml_quest.compose_role import (
    data_traits, read_composed, read_shapes, used_data
)
from ml_quest.compose_rows import source_names
from ml_quest.compose_shapes import Shapes, is_rows, use_texts
from ml_quest.formula_syntax import parse_formula

# 測れなかった所を埋めることと, 平均で縮めることを決める, 手順の設定の名前
FILLING = {"raw_values": "fill", "resize": "method"}

# 深度とほかの値を並べるか選ぶだけで, 距離を別の量に変えない関数
SIDE_BY_SIDE = ("cat", "stack", "where", "clip", "max", "min")

# 深度のカメラの扱いを伝える, 下書きの上の説明とデータの分析の手順の文
FILLED_NOTE = (
    "深度のカメラ {cameras} の値は、測った距離 (メートル) です。モデルの入力だけに使"
    "うので、測れなかった所を周りの測れた値で埋め、測れた所の平均で縮める手順を入れ"
    "ます。"
)
NEARNESS_NOTE = (
    "モデルには、近い所ほど大きい値になるように、1 ÷ 距離にした {names} を渡します。"
)
KEPT_NOTE = (
    "深度のカメラ {cameras} の値は、測った距離 (メートル) です。モデルの入力のほかに"
    "も使う式なので、測っていない距離が混ざらないように、測れなかった所は 0 のまま残"
    "し、縮めるときは最も近い 1 画素を選びます。正解や 3D の点にするときは、0 の所を"
    "除いてください。"
)


def depth_fillings(problem: dict, reading: Reading) -> dict[str, bool]:
    """
    式で使う深度のカメラごとに, 測れなかった所を埋めてよいかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行

    Returns
    ----------
    fillings: dict[str, bool]
        深度のカメラの式で使う名前から, モデルの入力だけに使っていれば True (深度の
        カメラのある記録でなければ空)
    """
    depths = [name for name, trait in data_traits(problem).items()
              if trait.get("depth")]
    if not depths:
        return {}
    used = source_names(reading.rows, used_data(problem, reading))
    shapes = Shapes(reading, read_shapes(problem, reading))
    fillings = {name: is_only_given(shapes, name) for name in depths
                if name in used}

    return fillings


def is_only_given(shapes: Shapes, name: str) -> bool:
    """
    深度を, モデルに渡す値を作るためだけに使っているかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (読んだ行を持つ. 直す所の無いもの)
    name: str
        深度の名前

    Returns
    ----------
    given: bool
        小さくするものや確認に使う値にそのまま使う所と, 3D の点を作る計算が無けれ
        ば True
    """
    reading = shapes.reading
    models, values = reading.models, {
        made: parse_formula(text, reading.models, mixed=True)
        for made, text in reading.values.items()
    }
    ends = [parse_formula(text, models, mixed=True) for text in (
        *(item["formula"] for item in reading.terms.values()),
        *(item["formula"] for item in reading.measures.values()),
        *(text for item in reading.states.values() for text in item.values()),
        *(item["start"] for item in reading.unknowns.values()
          if isinstance(item.get("start"), str)), *use_texts(reading)
    )]

    # 前後の行の深度と, 深度から作った途中の量の名前も, 深度と同じに見る. 途中の量
    # は互いを使うので, 数だけ繰り返せば全てに伝わる
    carried = {name, *(row for row, item in reading.rows.items()
                       if item["data"] == name)}
    for _ in values:
        carried |= {made for made, tree in values.items()
                    if carried & bare_names(tree, models)}
    given = not any(carried & bare_names(tree, models) for tree in ends) and (
        not any(is_projected(tree, carried, shapes)
                for tree in (*values.values(), *ends))
    )

    return given


def bare_names(tree: ast.AST, models: Mapping[str, dict]) -> set[str]:
    """
    モデルに渡さずに, そのまま計算に使う名前を返す関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木
    models: Mapping[str, dict]
        モデルの名前から, その決まり

    Returns
    ----------
    names: set[str]
        名前 (関数の名前は入らない)
    """
    names = {tree.id} if isinstance(tree, ast.Name) else set()
    parts: Iterable[ast.AST] = ast.iter_child_nodes(tree)
    if isinstance(tree, ast.Call):
        parts = [] if tree.func.id in models else [
            *tree.args, *(item.value for item in tree.keywords)
        ]
    for part in parts:
        names |= bare_names(part, models)

    return names


def is_projected(
    tree: ast.AST, carried: set[str], shapes: Shapes
) -> bool:
    """
    深度に, 画素や軸ごとに違うほかの値を掛ける計算が式にあるかを返す関数

    3D の点は, 画素ごとの向きか, カメラの内部の値を深度に掛けて作る

    Parameters
    ----------
    tree: ast.AST
        式の構文木
    carried: set[str]
        深度と, 深度から作った値の名前
    shapes: Shapes
        名前ごとの大きさ

    Returns
    ----------
    projected: bool
        あれば True (掛ける値の大きさが分からないときも True)
    """
    models, projected = shapes.reading.models, False
    for node in ast.walk(tree):
        parts: list[ast.AST] = []
        if isinstance(node, ast.BinOp) and (
            not isinstance(node.op, (ast.Add, ast.Sub))
        ):
            parts = [node.left, node.right]
        elif isinstance(node, ast.Call) and (
            node.func.id not in (*SIDE_BY_SIDE, *models)
        ):
            parts = [*node.args, *(item.value for item in node.keywords)]
        others = [part for part in parts
                  if not carried & bare_names(part, models)]
        if len(others) == len(parts):
            continue
        for sizes in map(shapes.tree, others):
            projected = projected or sizes is None or any(
                size != 1 and not is_rows(size) for size in sizes
            )

    return projected


def depth_steps(steps: list[dict], filled: bool) -> list[dict]:
    """
    深度のカメラの手順から, 埋めて平均する設定を, 使い方に合わせて外す関数

    Parameters
    ----------
    steps: list[dict]
        ML-EDA の下書きの手順
    filled: bool
        測れなかった所を埋めてよいか

    Returns
    ----------
    kept: list[dict]
        手順 (外すと, 測れなかった所は 0 のまま残り, 縮めるときは最も近い 1 画素を選
        ぶ)
    """
    kept = [
        {key: value for key, value in copy.deepcopy(step).items()
         if filled or key != FILLING.get(step["op"])} for step in steps
    ]

    return kept


def depth_sentences(problem: dict) -> list[str]:
    """
    深度のカメラの, 測れなかった所の扱いと縮め方を伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sentences: list[str]
        扱いごとの画面の文 (式で深度のカメラを使わないか, 式に直す所があれば空)
    """
    traits, reading = data_traits(problem), read_composed(problem)
    fillings = {} if reading.faults else depth_fillings(problem, reading)
    sentences = []
    for filled, note in ((True, FILLED_NOTE), (False, KEPT_NOTE)):
        names = [name for name, given in fillings.items() if given == filled]
        if not names:
            continue
        text = note.format(cameras="、".join(
            traits[name]["camera"] for name in names
        ))
        made = [value for value in reading.values for name in names
                if value.endswith(f"{name}{NEARNESS}")]
        if filled and made:
            text += NEARNESS_NOTE.format(names="、".join(made))
        sentences.append(text)

    return sentences
