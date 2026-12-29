"""
学習の後に使う値が, 正解と比べた式と同じモデルを使うかを見分ける

いつも平均を答えるのと変わらない式があるとき, その式で学んだモデルで作った値の良
し悪しは, 平均のことだけを伝えれば足りる. 作った値が学習のデータの写しかどうかを
重ねて伝えないように, ここではどの値がどの式とつながっているかを見分けるだけにす
る. 伝える文は ml_quest.composed が持つ
"""

import ast
from typing import Any, Iterable, Mapping

from ml_quest.compose_tuned import named
from ml_quest.formula_syntax import parse_formula


def shared_rows(config: Any) -> list[dict[str, str]]:
    """
    同じモデルを使う, 学習の後に使う値と小さくする式の組を並べる関数

    Parameters
    ----------
    config: Any
        実験の設定

    Returns
    ----------
    rows: list[dict[str, str]]
        使う値の名前 (use) と, 式の名前 (term) の行. 無ければ空

    Raises
    ----------
    ValueError
        式を読めない場合
    """
    compose = config.get("compose") if isinstance(config, dict) else None
    parts = compose if isinstance(compose, dict) else {}
    models, direct = named(parts.get("models")), direct_names(parts)

    # 後から追いかけるモデルと, 調整の前のモデルは, 元のモデルとみなす
    for name, item in models.items():
        leader = (item or {}).get("follows") or (item or {}).get("of")
        direct[name] = {*named({leader: None})} if leader else set()
    leaders = {name for name in models if not direct[name]}
    used = {
        kind: {str(name): reached([item["formula"]], models, direct) & leaders
               for name, item in (parts.get(kind) or {}).items()}
        for kind in ("uses", "terms")
    }
    rows = [
        {"use": use, "term": term} for use, held in used["uses"].items()
        for term, learned in used["terms"].items() if held & learned
    ]

    return rows


def direct_names(parts: Mapping[str, Any]) -> dict[str, set[str]]:
    """
    途中の量と繰り返しで変わる値について, 計算する式が直に使う名前を返す関数

    Parameters
    ----------
    parts: Mapping[str, Any]
        書いた式 (実験の設定の compose か, 同じ形の models, values, loops)

    Returns
    ----------
    direct: dict[str, set[str]]
        途中の量か変わる値の名前から, 式に書いた名前

    Raises
    ----------
    ValueError
        式を読めない場合
    """
    models = named(parts.get("models"))
    direct = {name: names_in([text], models)
              for name, text in named(parts.get("values")).items()}
    for loop in (parts.get("loops") or {}).values():
        for name, state in named((loop or {}).get("state")).items():
            direct[name] = names_in(state.values(), models)

    return direct


def names_in(texts: Iterable[Any], models: Iterable[str]) -> set[str]:
    """
    式に書いた名前を集める関数

    Parameters
    ----------
    texts: Iterable[Any]
        式
    models: Iterable[str]
        モデルの名前

    Returns
    ----------
    names: set[str]
        名前 (関数の名前も入る)
    """
    names = {node.id for text in texts
             for node in ast.walk(parse_formula(str(text), models, True))
             if isinstance(node, ast.Name)}

    return names


def reached(
    texts: Iterable[Any], models: Iterable[str],
    direct: Mapping[str, set[str]]
) -> set[str]:
    """
    式が使う名前を, 途中の量と繰り返しの値の元までたどって集める関数

    Parameters
    ----------
    texts: Iterable[Any]
        式
    models: Iterable[str]
        モデルの名前
    direct: Mapping[str, set[str]]
        名前から, その式が使う名前

    Returns
    ----------
    names: set[str]
        使う全ての名前
    """
    names, rest = set(), names_in(texts, models)
    while rest:
        names |= rest
        rest = {found for name in rest
                for found in direct.get(name, ())} - names

    return names
