"""
言語モデルを調整した実験で, 測った値が何に近づいたかを見たものかを見分ける

「正解の答え: ce(policy(qa, qa_mask), qa_labels)」のような値は, データの文が出や
すくなったかを測る. モデルが書いた文は読まないので, 良い値になっても, 書く文の中
身 (値段や日付など) が正しいとは言えない. ここでは, 何の文に近づけたかを見分ける
だけにする. 伝える文は ml_quest.composed が持つ
"""

import ast
from typing import Any, Iterable, Mapping

from ml_quest.compose_lines import TEXT_ENDINGS
from ml_quest.formula_syntax import normal_name, parse_formula

# 近づける相手の呼び名. 選ばれた答えと選ばれなかった答えの組, 教師のモデル, 問いか
# 会話の後の正解の答え, 文だけの順に見分ける
CHOSEN = "選ばれた返事"
TEACHER = "教師のモデル"
ANSWER = "正解の文"
TEXT = "データの文"

# データの点や印を使う式では, 何に近づけたかを 1 つの語で言えない
UNNAMED = ""


def tuned_rows(config: Any) -> list[dict[str, Any]]:
    """
    言語モデルの調整で, 何の文に近づけたかの行を作る関数

    Parameters
    ----------
    config: Any
        実験の設定

    Returns
    ----------
    rows: list[dict[str, Any]]
        近づける相手の呼び名 (toward. 1 つの語で言えなければ空) の 1 行. 文の行
        が無い課題では空

    Raises
    ----------
    ValueError
        式を読めない場合
    """
    compose = config.get("compose") if isinstance(config, dict) else None
    parts = compose if isinstance(compose, dict) else {}
    texts = named(parts.get("sequences"))
    if not texts:
        return []
    models = named(parts.get("models"))
    trees = {name: parse_formula(str(text), models, True)
             for name, text in named(parts.get("values")).items()}
    aims = [parse_formula(str(item["formula"]), models, True)
            for item in (parts.get("terms") or {}).values()]

    # 途中の量の名前は, その式で使う名前に替えて数える
    origins: dict[str, set[str]] = {}
    for name, tree in trees.items():
        origins[name] = origins_of(tree, origins)
    used = {name for tree in aims for name in origins_of(tree, origins)}
    columns = {normal_name(column) for item in texts.values()
               for column in item.values()}
    joints = named(named(config.get("language")).get("joined"))
    columns |= {normal_name(column) for parts in joints.values()
                for column in parts}
    data = named((config.get("data") or {}).get("names"))
    if any(is_compared(tree, texts, origins)
           for tree in [*aims, *trees.values()]):
        toward = CHOSEN
    elif any(name in used and item.get("frozen")
             for name, item in models.items()):
        toward = TEACHER
    elif used & (set(data) - columns):
        toward = UNNAMED
    elif any(set(item) - {"answer"} for item in texts.values()):
        toward = ANSWER
    else:
        toward = TEXT

    return [{"toward": toward}]


def named(items: Any) -> dict[str, Any]:
    """
    名前を, 式を読んだときの字の形にそろえる関数

    Parameters
    ----------
    items: Any
        名前から中身 (無ければ None)

    Returns
    ----------
    named: dict[str, Any]
        そろえた名前から中身
    """
    found = {normal_name(name): item for name, item in (items or {}).items()}

    return found


def origins_of(
    tree: ast.expr, origins: Mapping[str, set[str]]
) -> set[str]:
    """
    式が使う名前を, 途中の量の元までたどって集める関数

    Parameters
    ----------
    tree: ast.expr
        式
    origins: Mapping[str, set[str]]
        途中の量の名前から, その式が使う名前

    Returns
    ----------
    names: set[str]
        途中の量でない名前
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names |= origins.get(node.id, {node.id})

    return names


def is_compared(
    tree: ast.expr, texts: Iterable[str], origins: Mapping[str, set[str]]
) -> bool:
    """
    違う文の行を, 引き算で比べる式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式
    texts: Iterable[str]
        文の行の名前
    origins: Mapping[str, set[str]]
        途中の量の名前から, その式が使う名前

    Returns
    ----------
    compared: bool
        選ばれた答えと選ばれなかった答えのように, 2 つの文の行の差を使う式なら
        True
    """
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub)):
            continue
        left, right = (
            {text for text in texts if names & {
                text, *(text + ending for ending in TEXT_ENDINGS)
            }} for names in (origins_of(node.left, origins),
                             origins_of(node.right, origins))
        )
        if left and right and left != right:
            return True

    return False


def seen_text(row: Mapping[str, Any], count: int) -> str:
    """
    測った値が, 書く文の中身を見たものではないことを伝える文を返す関数

    Parameters
    ----------
    row: Mapping[str, Any]
        tuned_rows の行
    count: int
        結論で比べた値の数

    Returns
    ----------
    text: str
        画面の文
    """
    start = "この値は、" if count == 1 else "これらの値は、"
    seen = (f"{row['toward']}と同じ言い方に近づいたかを見たもので、"
            if row["toward"] else "書いた式を計算したもので、")

    return f"{start}{seen}モデルが書く文の中身が正しいかは見ていません。"
