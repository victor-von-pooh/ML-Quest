# 役割「式で組み立てる」の, 始めの値を何通りも試して一番良い答えを残す書き方
# (「x: 求める 32, 始め 16 通り」). ML-Found は始めの値の違う組を同時に解く. 使え
# ない課題は書き出す前に伝え, README と学習の結果の文も, 使える課題にだけ勧める
import ast
import re
from typing import Any, Mapping, Optional

from ml_quest.compose_lines import (
    STARTS_PIECE, Reading, plain_line, row_of, split_head, split_outside
)
from ml_quest.compose_search import SEARCHED
from ml_quest.formula_syntax import (
    DRAWS, FormulaError, parse_formula, relation_of
)

# 試せる数の上限 (ML-Found と同じ) と, 初めに勧める数, 答えが割れたときに次に試
# す数の倍率
MOST_STARTS = 1000
USUAL_STARTS = 16
MORE_TIMES = 4

# 始めの値を何通りも同時には試せない課題での, 代わりの方法
SEED_WAY = ("消してから、学習の画面で「乱数シード」を変えて何回か学習し、良い答え"
            "を選んでください。")


def starts_example(count: int = USUAL_STARTS) -> str:
    """
    始めの値を何通りも試す, 画面での書き方を返す関数

    Parameters
    ----------
    count: int = USUAL_STARTS
        試す数

    Returns
    ----------
    example: str
        求める値の行に書き足す項目
    """
    example = f"始め {count} 通り"

    return example


def starts_count(reading: Reading) -> int:
    """
    始めの値を何通り試すかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    count: int
        試す数 (書いていなければ 1)
    """
    count = max(reading.starts.values(), default=1)

    return count


def more_starts(count: int) -> int:
    """
    答えが割れたときに, 次に試す数を返す関数

    Parameters
    ----------
    count: int
        今の数

    Returns
    ----------
    more: int
        次の数 (上限まで)
    """
    more = min(max(count, 1) * MORE_TIMES, MOST_STARTS)

    return more


def is_settled(item: Mapping[str, Any]) -> bool:
    """
    何通り試しても, 始めの値が変わらない求める値かを返す関数

    Parameters
    ----------
    item: Mapping[str, Any]
        求める値の設定 (ML-Found の unknowns の 1 つ)

    Returns
    ----------
    settled: bool
        始めの値を, 数か, 乱数を使わない式で決めていれば True
    """
    start = item.get("start")
    if start is None:
        return False
    try:
        tree = parse_formula(str(start))
    except FormulaError:
        return True
    drawn = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in DRAWS for node in ast.walk(tree)
    )

    return not drawn


def starts_fault(
    unknowns: Mapping[str, Mapping], models: Mapping,
    terms: Mapping[str, Mapping], best: Optional[str], stepped: bool
) -> str:
    """
    始めの値を何通りも試せない課題で, その理由を返す関数

    ML-Found が starts を受け取らない課題と同じ. 問いに書いた行と, 書き出した
    config のどちらからも聞けるように, 要るものだけを受け取る. 入れたデータは,
    モデルの無い課題なら毎回全ての行を使うので, 何通り試しても同じ式になる. 小
    分けに渡すのは, モデルを学習する課題だけ

    Parameters
    ----------
    unknowns: Mapping[str, Mapping]
        求める値の設定
    models: Mapping
        学習するモデル
    terms: Mapping[str, Mapping]
        小さくする式と守る条件
    best: Optional[str]
        最良の時点を選ぶ値の名前
    stepped: bool
        小さくする式か守る条件の値がとびとびに変わり, 勾配を使わずに探すか

    Returns
    ----------
    message: str
        理由の文 (使えるなら空)
    """
    moved = any("moves" in item for item in terms.values())

    # 守る条件を探すのは, モデルの無い課題だけ. モデルがあれば, 条件によらず使え
    # ない (モデルを呼ぶ式は, モデルの名前を渡さないと読めない)
    held = moved and not models and any(
        relation_of(parse_formula(item["formula"])) for item in terms.values()
    )
    message = ""
    if models:
        message = (
            "始めの値を何通りも試せるのは、求める値だけで決まる課題です。モデル"
            f"を学習する課題では使えません。{SEED_WAY}"
        )
    elif any({*SEARCHED, "search"} & set(item) for item in unknowns.values()):
        message = (
            f"{'、'.join(SEARCHED.values())}を求める課題では、いつも多くの答え"
            "を試して一番良いものを残すので、始めの値の数は書けません。"
        )
    elif stepped:
        message = (
            "小さくする式か守る条件の値が、個数や順位のようにとびとびに変わる課"
            "題では、書かなくても、範囲の中の多くの答えを試して一番良いものを残"
            "します。始めの値の数は消してください。"
        )
    elif moved and held:
        message = (
            "「(… だけ)」で式ごとに動かすものを分け、守る条件もある課題では、ど"
            "の答えが一番良いかを 1 つの値で比べられないので、始めの値を何通り"
            "も試せません。"
        )
    elif moved and best is None:
        message = (
            "「(… だけ)」で式ごとに動かすものを分けた課題では、どの答えを残すか"
            "を決める値が要ります。確認に使う値の 1 つに、「半径 (大きいほど良"
            "い、最良の時点を選ぶ): min(r)」のように「最良の時点を選ぶ」を書き"
            "足してください。何通りも試さないなら、"
        )
    elif unknowns and all(map(is_settled, unknowns.values())):
        message = (
            "求める値の全てに決まった始めの値を書いたので、何通り試しても同じ答"
            "えになります。決まった始めの値を消すか、「始め 0.5 + 0.1 * normal("
            "3)」のように乱数を足してください。何通りも試さないなら、"
        )

    return message


def starts_faults(reading: Reading) -> list[tuple[str, str, str]]:
    """
    始めの値を何通り試すかの, 直す所を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (ほかに直す所の無いもの)

    Returns
    ----------
    faults: list[tuple[str, str, str]]
        求める値の名前, 直す所の文, 直した行の例 (直す所が無ければ空)
    """
    count = starts_count(reading)
    if count == 1:
        return []
    first = next(iter(reading.starts))
    different = next((name for name, other in reading.starts.items()
                      if other != reading.starts[first]), "")
    message = (
        "「試しながら探す」と書いた課題では、範囲の中の多くの答えを試して一番良"
        "いものを残すので、始めの値の数は使いません。消してください。始めの値を"
        "変えて試す方を使うなら、「試しながら探す」を消します。"
    ) if reading.tries else starts_fault(
        reading.unknowns, reading.models, reading.terms, reading.best,
        bool(reading.stepped)
    )
    if message:
        faults = [(first, message, changed_starts(reading, first))]
    elif different:
        faults = [(different, (
            "始めの値は、全ての求める値でまとめて変えます。何通り試すかは、"
            f"{first} の行の「{starts_example(reading.starts[first])}」と同じ"
            "数にするか、どれか 1 つの行にだけ書いてください。"
        ), changed_starts(reading, different))]
    elif count > MOST_STARTS:
        faults = [(first, (
            f"始めの値を試せるのは、{MOST_STARTS:,} 通りまでです。"
        ), changed_starts(reading, first, MOST_STARTS))]
    else:
        faults = []

    return faults


def changed_starts(
    reading: Reading, name: str, count: Optional[int] = None
) -> str:
    """
    求める値の行の, 始めの値を何通り試すかを直した例を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        求める値の名前
    count: Optional[int] = None
        直した数 (None なら消す)

    Returns
    ----------
    example: str
        直した行
    """
    _, line = reading.lines[("names", name)]
    head, sign, body = split_head(plain_line(line))
    changed = [] if count is None else [starts_example(count)]
    written = re.sub(r"^求める\s*[,:]?\s*", "", body)
    pieces = [part for piece in split_outside(written, ",") for part in (
        changed if STARTS_PIECE.fullmatch(piece) else [piece]
    )]
    example = row_of(head, sign, f"求める {', '.join(pieces)}".strip())

    return example
