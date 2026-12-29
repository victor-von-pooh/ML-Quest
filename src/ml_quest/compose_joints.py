# 役割「式で組み立てる」の「文」の行で, 資料と質問のように 2 つ以上の列をつない
# で, 1 つの問いにする部分. つなぐのは学習のコードと推論パッケージで, 表の列は分
# けたまま書き出す. つなぎ方 (前後の空白を除き, 書いた順に空の行を挟み, 空の列は
# 飛ばす) は, ML-Inference の joined_text と同じ. 変えると, 推論で, 学習のときと
# 違う文を渡すことになる
import json
from typing import Any, Mapping

from ml_quest.compose_lines import Reading

# 2 つの件が同じ文になる割合が, これ以下の列なら, 同じ文の件をまとめても, 1 つの
# まとまりに多くの件が集まらない
ALIKE = 0.05

# config の文の節に足す, つなぐ列の一覧
JOINT_LINES = """\
  # 書いた順に空の行を挟んでつなぎ, 1 つの問いにする列. 空の列は飛ばす
  joined:
"""

# つなぐ列を, 番号の並びにする列と分ける行
JOINT_USES = """
    # つなぐ列は, つないだ後の列だけを番号の並びにする
    for columns in cfg.language.joined.values():
        uses.update({column: "part" for column in columns})"""

# つなぐ列が, どれも空の件を除く行
JOINT_LOST = """
    lost.update({
        row: "問いの列がどれも空" for name in cfg.language.joined
        for row, text in enumerate(values[name]) if not text
    })"""

# 同じ問いを伝える文で並べる, つなぐ前の列の名前
JOINT_LISTED = """
    listed = "、".join(cfg.language.joined.get(column, [column]))"""

# 書き出すコードの, 列をつなぐ関数
JOINT_PART = '''

def joined_text(cells: Any) -> str:
    """
    1 つの件の, いくつかの列の文を, 空の行を挟んで 1 つの文につなぐ関数

    推論パッケージも同じつなぎ方をする. ここだけを変えると, 推論で違う文を渡すこ
    とになる

    Parameters
    ----------
    cells: Any
        つなぐ順に並べた文

    Returns
    ----------
    text: str
        前後の空白を除いてつないだ文 (空の文は飛ばす)
    """
    text = "\\n\\n".join(filter(None, (cell.strip() for cell in cells)))

    return text


def join_columns(cfg: Any, tensors: dict) -> dict:
    """
    問いに使ういくつかの列を, 1 つの文の列につなぐ関数

    Parameters
    ----------
    cfg: Any
        config (language.joined)
    tensors: dict
        分割の名前から, 名前を付けたデータ (番号の並びにする前)

    Returns
    ----------
    joined: dict
        つないだ文の列を足し, つなぐだけの列を除いたデータ
    """
    uses, joined = text_uses(cfg), {}
    for split, values in tensors.items():
        joined[split] = {name: value for name, value in values.items()
                         if uses.get(name) != "part"}
        for name, columns in cfg.language.joined.items():
            joined[split][name] = [joined_text(cells) for cells in zip(
                *(values[column] for column in columns)
            )]

    return joined
'''


def joint_config(reading: Reading) -> str:
    """
    config の文の節に足す, つなぐ列の行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    text: str
        joined の行 (つなぐ列が無ければ空)
    """
    if not reading.joints:
        return ""
    text = JOINT_LINES + "".join(
        f"    {json.dumps(name, ensure_ascii=False)}: "
        f"{json.dumps(columns, ensure_ascii=False)}\n"
        for name, columns in reading.joints.items()
    )

    return text


def gathered_column(
    columns: list[str], traits: Mapping[str, Mapping[str, Any]]
) -> str:
    """
    問いにつなぐ列のうち, 同じ値の件を同じ側に入れて分ける列を選ぶ関数

    同じ資料を学習用と検証用の両方に入れないように, 初めに書いた列を選ぶ. ただ
    し, どの件にもほとんど同じ文が入った列や, 空の件がある列でまとめると, 1 つの
    まとまりが大きくなって分けられないので, 飛ばす

    Parameters
    ----------
    columns: list[str]
        つなぐ列の, 式での名前
    traits: Mapping[str, Mapping[str, Any]]
        データの名前から, データを入れたときの記録 (数だけの列には無いことがあ
        る)

    Returns
    ----------
    name: str
        列の名前
    """
    known = [name for name in columns if name in traits]
    usable = [name for name in known if not traits[name].get("lacking")] or [
        name for name in columns if name not in traits
    ] or known
    alike = {name: traits.get(name, {}).get("alike", 0) for name in usable}
    name = next((name for name in usable if alike[name] <= ALIKE),
                min(usable, key=lambda name: alike[name]))

    return name
