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
from ml_quest.compose_shapes import Shapes, calls_of, is_rows, use_texts
from ml_quest.formula_syntax import constant_number, parse_formula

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
SAME_MARK_NOTE = (
    "埋めた後に計算するので、式の {marks} はどの画素でも同じ値になり、モデルは測れな"
    "かった所を見分けられません。計算で作った記録で比べると、見分けられるようにする"
    "より、埋めた方が、続けて動かしたときの成功率が高くなりました。見分けられるよう"
    "にするなら、データの分析の手順で、{cameras} の「測れなかった所の扱い」と「元の"
    "数の縮め方」を既定に戻してください。"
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
    models, values = reading.models, made_trees(reading)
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


def made_trees(reading: Reading) -> dict[str, ast.expr]:
    """
    途中の量の式を読む関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    values: dict[str, ast.expr]
        途中の量の名前から, 式の構文木
    """
    values = {made: parse_formula(text, reading.models, mixed=True)
              for made, text in reading.values.items()}

    return values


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


class Marks:
    """
    測れた所かを 0 と比べて調べた結果 (印) が, モデルに渡す値に残るかを調べるクラス

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        深度の名前
    """
    def __init__(self, reading: Reading, name: str):
        # 前後の行の深度も, 測れなかった所は 0
        self.models, self.values = reading.models, made_trees(reading)
        self.zeros = {name, *(row for row, item in reading.rows.items()
                              if item["data"] == name)}

        # モデルに渡す値の式を保存
        self.given = [
            part for model in reading.models
            for call in calls_of(reading, model)
            for part in (*call.args, *(item.value for item in call.keywords))
        ]

    def found(self) -> list[str]:
        """
        モデルに渡す値に残る印の式を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        marks: list[str]
            0 と比べる式 (同じ式は 1 度だけ. 残らなければ空)
        """
        marks = [*dict.fromkeys(mark for tree in self.given
                                for mark in self.kept(tree))]

        return marks

    def kept(self, tree: ast.AST) -> list[str]:
        """
        式の値に残る印を返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        marks: list[str]
            0 と比べる式. 距離を選ぶ条件と, 距離に掛ける印は, 測れなかった所を 0 に
            するだけなので入れない
        """
        if isinstance(tree, ast.Name):
            made = self.values.get(tree.id)
            return [] if made is None else self.kept(made)
        if isinstance(tree, ast.Compare):
            return [ast.unparse(tree)] if self.is_mark(tree) else []

        parts = self.parts(tree)
        chosen = isinstance(tree, ast.Call) and tree.func.id == "where"
        scaled = isinstance(tree, ast.BinOp) and (
            not isinstance(tree.op, (ast.Add, ast.Sub))
        )
        if chosen or scaled:
            far = [part for part in parts if self.is_distance(part)]
            parts = far or parts
        marks = [mark for part in parts for mark in self.kept(part)]

        return marks

    def parts(self, tree: ast.AST) -> list[ast.AST]:
        """
        式を作る, 1 つ内側の式を返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        parts: list[ast.AST]
            内側の式 (モデルの出力には印が残らないので, モデルを呼ぶ式では空)
        """
        if not isinstance(tree, ast.Call):
            parts = [*ast.iter_child_nodes(tree)]
        elif tree.func.id in self.models:
            parts = []
        else:
            parts = [*tree.args, *(item.value for item in tree.keywords)]

        return parts

    def is_distance(self, tree: ast.AST) -> bool:
        """
        式の値に, 深度の距離が残るかを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        distance: bool
            残れば True (比べた結果だけなら False)
        """
        if isinstance(tree, ast.Compare):
            distance = False
        elif isinstance(tree, ast.Name):
            distance = tree.id in self.zeros or (
                tree.id in self.values
                and self.is_distance(self.values[tree.id])
            )
        else:
            distance = any(map(self.is_distance, self.parts(tree)))

        return distance

    def is_mark(self, tree: ast.Compare) -> bool:
        """
        深度の測れた所かを調べる式かを返す関数

        Parameters
        ----------
        tree: ast.Compare
            比べる式

        Returns
        ----------
        mark: bool
            測れなかった所が 0 の値を, 0 と比べていれば True
        """
        sides = [tree.left, *tree.comparators]
        mark = any(constant_number(side) == 0 for side in sides) and any(
            self.is_zeroed(side) for side in sides
        )

        return mark

    def is_zeroed(self, tree: ast.AST) -> bool:
        """
        測れなかった所だけが 0 の値かを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        zeroed: bool
            深度と, その一部を選んだ値と, 測れなかった所を 0 にした値なら True
        """
        while isinstance(tree, ast.Subscript):
            tree = tree.value
        if not isinstance(tree, ast.Name):
            return False
        made = self.values.get(tree.id)
        zeroed = tree.id in self.zeros or (
            isinstance(made, ast.Call) and made.func.id == "where"
            and isinstance(made.args[0], ast.Compare)
            and self.is_mark(made.args[0])
            and constant_number(made.args[-1]) == 0
        )

        return zeroed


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
                if value.endswith(f"{name}{NEARNESS}")
                and value not in reading.spread]
        if filled and made:
            text += NEARNESS_NOTE.format(names="、".join(made))
        same = {name: Marks(reading, name).found() for name in names} if (
            filled
        ) else {}
        marked = [name for name, marks in same.items() if marks]
        if marked:
            text += SAME_MARK_NOTE.format(
                marks="、".join(mark for name in marked for mark in same[name]),
                cameras="、".join(traits[name]["camera"] for name in marked)
            )
        sentences.append(text)

    return sentences
