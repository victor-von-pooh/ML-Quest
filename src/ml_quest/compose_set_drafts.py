# 1 件に 2 種類以上の配列を使う課題 (部品にかかる力, 形, 温度の分布から, 部品が動い
# た量を求める計算など) の, 役割「式で組み立てる」の欄に入れる式の例
import re
from typing import NamedTuple, Sequence

# 例の名前
SETS_KIND = "sets"

# 使う値の名前に入れると, 欄の書き方と紛れる文字
MARKS = re.compile(r"[:=()#、,]")


class Sets(NamedTuple):
    """
    1 件にそろえた配列の, 式の例に入れる名前と形

    Attributes
    ----------
    inputs: tuple[tuple[str, tuple[int, ...]], ...]
        入力の配列の, 式で使う名前と 1 件の形 (先頭だけは, チャンネルの軸を必ず
        持つ)
    origins: tuple[str, ...]
        入力の配列の, フォルダかファイルに書いてあった名前
    target: str
        求めたい配列の, 式で使う名前
    sought: str
        求めたい配列の, フォルダかファイルに書いてあった名前
    """
    inputs: tuple[tuple[str, tuple[int, ...]], ...]
    origins: tuple[str, ...]
    target: str
    sought: str


def set_draft(sets: Sets) -> dict[str, str]:
    """
    そろえた配列の全てから, 求めたい配列を計算する式の例を作る関数

    Parameters
    ----------
    sets: Sets
        配列の名前と形

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    (first, grid), *others = sets.inputs
    ports, given, made = [first], [first], []
    for name, shape in others:
        flat = shape == grid[1:]
        if flat and len(shape) == 2:
            # 縦と横だけの配列は, そのままだと時系列と紛れる
            ports.append(f"画像 {name}")
            given.append(name)
        elif flat:
            # 先頭の入力と同じ格子の場. チャンネルの軸を足して, 形をそろえる
            field = f"{name}_field"
            sizes = ", ".join(map(str, (1, *shape)))
            made.append(f"{field} = reshape({name}, -1, {sizes})")
            ports.append(field)
            given.append(field)
        else:
            ports.append(name)
            given.append(name)
    call = f"F({', '.join(given)})"
    label = sets.sought if not MARKS.search(sets.sought) else "求めた配列"
    lines = [
        f"# 入れた配列に合わせてあります。F は、{'、'.join(sets.origins)} から "
        f"{sets.sought} を求めるモデルです",
        *made, f"F: モデル {', '.join(ports)} -> {sets.target} と同じ",
        f"予測 = {call}"
    ]
    draft = {
        "names": "\n".join(lines),
        "terms": f"差: mse(予測, {sets.target})",
        "measures": f"相対誤差 (小さいほど良い): norm(予測 - {sets.target}) / "
                    f"norm({sets.target})",
        "uses": f"{label} ({sets.target} と並べる): 予測"
    }

    return draft


def field_names(names: Sequence[str]) -> list[str]:
    """
    例が, 形をそろえた配列に付ける名前を返す関数

    Parameters
    ----------
    names: Sequence[str]
        入力の配列の, 式で使う名前

    Returns
    ----------
    made: list[str]
        名前 (データの名前と重なれば, 例は使えない)
    """
    made = [f"{name}_field" for name in names]

    return made
