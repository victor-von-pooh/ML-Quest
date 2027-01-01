# 役割「式で組み立てる」の, 文と, 続きを書く形の学習済みの言語モデルの突き合わせ.
# 文の行の列がデータにあるか, 調整の前のモデルの相手がいるか, モデルと正解の渡
# し方が合うかを確かめる. 画面が書いた行をその場で確かめるので, PyTorch を読
# まない
import ast
import re
from typing import Any, Mapping, Optional

from ml_quest.compose_hints import (
    IMAGE_EXAMPLE, READY_EXAMPLE, SOUND_EXAMPLE
)
from ml_quest.compose_joints import gathered_column
from ml_quest.compose_lines import SCORED, TEXT_ENDINGS, Reading
from ml_quest.compose_shapes import followed
from ml_quest.formula_syntax import near_names, parse_formula

# 2 つ目に, 正解のトークンの番号を受け取る関数
LABELED = ("ce", "logp", "pick")

# 文と会話の行の書き方ごとの, 列の使い方の呼び名
USES = {"prompt": "問い", "answer": "答え", "whole": "文の全体",
        "talk": "会話の全体", "front": "会話の前の部分", "rest": "会話の続き"}


def is_nested(value: Any) -> bool:
    """
    表のセルの値が, 1 つの文でなく, 発言などの並びかを返す関数

    Parameters
    ----------
    value: Any
        セルの値

    Returns
    ----------
    nested: bool
        並びか辞書か, 発言の並びを文字にしたものなら True
    """
    if not isinstance(value, str):
        return hasattr(value, "__len__")

    # CSV に書いた発言の並びは, [{'role': 'user', 'content': ... の形の文字にな
    # っている ({"messages": [...]} のように, 外側が辞書のものもある)
    if not value.lstrip().startswith(("[", "{")):
        return False
    plain = "".join(value.split()).replace("'", '"')
    opened = plain.startswith('[{"') or (
        plain.startswith('{"') and ':[{"' in plain
    )
    nested = opened and any(
        all(f'"{key}":' in plain for key in keys)
        for keys in (("role", "content"), ("from", "value"))
    )

    return nested


def is_ready(reading: Reading, name: str) -> bool:
    """
    学習済みのモデルか, その調整の前のモデルかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    ready: bool
        学習済みの言語モデルか, 画像か音の公開のモデルなら True
    """
    ready = "pretrained" in followed(reading, name)

    return ready


def is_language(reading: Reading, name: str) -> bool:
    """
    学習済みの言語モデルか, その調整の前のモデルかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    language: bool
        続きを書く形の言語モデルなら True
    """
    language = is_ready(reading, name) and (
        "reads" not in followed(reading, name)
    )

    return language


def ready_names(reading: Reading) -> list[str]:
    """
    学習済みの言語モデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    names: list[str]
        重みを別に持つモデルの名前 (LoRA を切って呼ぶだけのものは除く)
    """
    names = [name for name, network in reading.networks.items()
             if "of" not in network and is_language(reading, name)]

    return names


def learned_names(reading: Reading) -> list[str]:
    """
    学習する学習済みのモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        固定していないモデルの名前
    """
    names = [name for name in ready_names(reading)
             if not reading.models[name].get("frozen")]

    return names


def writing_names(reading: Reading) -> list[str]:
    """
    学習の後に, 新しい文の続きを書かせる言語モデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        文か会話の行を学ぶモデルの名前 (手本にする固定したモデルは除く)
    """
    names = learned_names(reading) if reading.sequences else []

    return names


def text_uses(reading: Reading) -> dict[str, list[tuple[str, str]]]:
    """
    文と会話の行で使う列ごとの, 使い方を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    uses: dict[str, list[tuple[str, str]]]
        列の名前から, 使い方 (USES のキー) と文の名前の並び (つないだ問いは,
        つなぐ前の列ごと)
    """
    uses: dict[str, list[tuple[str, str]]] = {}
    for name, item in reading.sequences.items():
        talk, parted = "scored" in item, "prompt" in item
        kinds = {
            "prompt": "front" if talk else "prompt",
            "answer": ("rest" if talk else "answer") if parted else (
                "talk" if talk else "whole"
            )
        }
        for part, use in kinds.items():
            if part not in item:
                continue
            for column in reading.joints.get(item[part], [item[part]]):
                uses.setdefault(column, []).append((use, name))

    return uses


def talk_fronts(reading: Reading) -> dict[str, Optional[str]]:
    """
    会話の行で正解にする列ごとの, 前の発言の入った列を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    fronts: dict[str, Optional[str]]
        assistant の発言を正解にする列の, 式での名前から, その前に付ける列の
        名前 (1 つの列に会話の全体があれば None. 書いた順)
    """
    fronts = {item["answer"]: item.get("prompt")
              for item in reading.sequences.values() if "scored" in item}

    return fronts


def talk_columns(reading: Reading) -> list[str]:
    """
    会話の行で使う列の, 式での名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    columns: list[str]
        列の名前 (前に付ける列も入れる. 重なりは除く)
    """
    columns = list(dict.fromkeys(
        name for answer, front in talk_fronts(reading).items()
        for name in (front, answer) if name is not None
    ))

    return columns


def asked_name(
    reading: Reading, traits: Optional[Mapping[str, Mapping]] = None
) -> str:
    """
    同じ問いの行をまとめるときに見る列の, 式での名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (文の行が 1 つ以上)
    traits: Optional[Mapping[str, Mapping]] = None
        データの名前から, データを入れたときの記録 (つないだ問いで, まとめる列を
        選ぶのに使う)

    Returns
    ----------
    name: str
        問いの列 (問いの無い文と会話なら, その列. つないだ問いなら, つなぐ列の 1
        つ)
    """
    items = list(reading.sequences.values())
    name = next((item["prompt"] for item in items if "prompt" in item),
                items[0]["answer"])
    if name in reading.joints:
        name = gathered_column(reading.joints[name], traits or {})

    return name


def text_faults(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> list[tuple[str, str]]:
    """
    文の行の, 直す所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (1 件の中身で学ぶデータなら None)

    Returns
    ----------
    faults: list[tuple[str, str]]
        直す行の名前と, 文
    """
    faults = []
    if reading.sequences and not reading.broken and not any(
        is_language(reading, name) for name in reading.models
    ):
        faults.append((next(iter(reading.sequences)), (
            "文を番号の並びにするには、その文を読む学習済みのモデルが要ります。"
            f"「{READY_EXAMPLE}」のような行を足してください。"
        )))
    talks = talk_columns(reading)
    for column, uses in text_uses(reading).items():
        name, kinds = uses[0][1], list(dict.fromkeys(use for use, _ in uses))
        if data and column not in data and kinds == ["front"]:
            faults += [(name, front_message(reading, name, data))
                       for _, name in uses]
        elif column not in data:
            near, parts = near_names(column, data), listed_parts(column, data)
            faults.append((name, (
                f"{column} という名前がありません。"
                + (f"2 つ以上の列を問いに使うなら、「文 {', '.join(parts)} に続"
                   "けて …」のように、「, 」で並べてください。" if parts else
                   ("近い名前" if near else "使える名前")
                   + f": {'、'.join(near or data) or 'ありません'}。")
            )))
        elif data[column] is None:
            row, unit = ("会話", "1 つの会話") if column in talks else (
                "文", "1 件の文"
            )
            faults.append((name, (
                f"「{row}」の行で使えるのは、表の列です。1 行に {unit}を入れた"
                "表 (CSV や JSONL) のデータにしてください。"
            )))
        elif len(kinds) > 1:
            faults.append((uses[-1][1], (
                f"{column} を、{'としても、'.join(USES[kind] for kind in kinds)}"
                "としても使っています。使い方で番号の付け方が変わるので、デー"
                "タに同じ中身の列を別の名前で足して、そちらを使ってください。"
            )))
        elif kinds == ["rest"] and len({
            reading.sequences[name]["prompt"] for _, name in uses
        }) > 1:
            # 正解にする所は, 前に付けた会話によって変わる
            faults.append((uses[-1][1], (
                f"{column} を、違う列の続きとして 2 回使っています。前に付ける列"
                "ごとに番号の付け方が変わるので、データに同じ中身の列を別の名前"
                "で足して、そちらを使ってください。"
            )))
        elif kinds[0] in ("talk", "rest") and column + SCORED in data:
            # 正解にする所の印を, 同じ名前で列に足す
            faults.append((name, (
                f"データに {column + SCORED} という列があります。会話 {column} "
                "の正解にする所を、同じ名前で書き出すので、列の名前を替えてくだ"
                "さい。"
            )))

    # つないだ問いも, 列の名前から決まる名前で列に足す
    faults += [(name, (
        f"データに {item['prompt']} という列があります。つないだ問いを同じ名前"
        "で書き出すので、列の名前を替えてください。"
    )) for name, item in reading.sequences.items()
        if item.get("prompt") in reading.joints and item["prompt"] in data]

    # 文の行から決まる名前 (後ろに _mask と _labels を付けたもの) の重なり
    known = [*reading.places, *reading.constants, *reading.unknowns,
             *reading.sequences, *reading.models, *reading.outputs,
             *reading.values, *reading.states]
    for name in reading.sequences:
        for text in (name + ending for ending in TEXT_ENDINGS):
            if text in known:
                faults.append((name, (
                    f"{text} は、文 {name} から決まる名前です。同じ名前を付け"
                    "た行の名前を替えてください。"
                )))

    return faults


def listed_parts(column: str, data: Mapping[str, Any]) -> list[str]:
    """
    「資料と質問」のように, 列の名前を「と」などでつないで書いた語を分ける関数

    Parameters
    ----------
    column: str
        表に無い名前
    data: Mapping[str, Any]
        データの名前

    Returns
    ----------
    parts: list[str]
        分けた列の名前 (分けても表に無い名前が残れば空)
    """
    parts = re.split("と|や|_", column)
    listed = parts if len(set(parts)) > 1 and all(
        part in data for part in parts
    ) else []

    return listed


def front_message(
    reading: Reading, name: str, data: Mapping[str, Any]
) -> str:
    """
    会話の前に付ける列がデータに無いことと, 書く列の選び方を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        会話の行の名前
    data: Mapping[str, Any]
        データの名前

    Returns
    ----------
    message: str
        画面の文
    """
    front, answer = (reading.sequences[name][part]
                     for part in ("prompt", "answer"))
    left = [column for column in data if column not in talk_columns(reading)]
    message = (
        f"データに {front} という列がありません。{front} の所には、{answer} より"
        "前の発言 (初めの問いなど) が入った列の名前を書いてください。"
    ) + (f"使える名前: {'、'.join(left)}。" if left else (
        "その列が表に無ければ、足した表を入れ直してください。"
    ))

    return message


def settle_untuned(reading: Reading) -> list[tuple[str, str]]:
    """
    調整の前のモデルの行を, ML-Found の書き方に直す関数

    相手が LoRA なら, 同じモデルを LoRA を切って呼ぶ (重みは 1 つで済む).
    全ての重みを学習するなら, 始めの重みを持つもう 1 つのモデルにする

    Parameters
    ----------
    reading: Reading
        読んだ行 (models と networks を直す)

    Returns
    ----------
    faults: list[tuple[str, str]]
        直す行の名前と, 文
    """
    faults = []
    for name, model in reading.models.items():
        owner = model.get("of")
        if owner is None:
            continue
        leader = reading.models.get(owner)
        others = [item for item in reading.models if item != name]
        if leader is None or owner == name:
            message = (
                f"{owner} というモデルがありません。モデルの名前: "
                f"{'、'.join(others) or 'ありません'}。"
            )
        elif "pretrained" not in reading.networks[owner]:
            message = (
                f"「調整の前」と書けるのは、学習済みのモデルだけです。{owner} は"
                "学習済みのモデルではありません。"
            )
        elif leader.get("frozen"):
            message = (
                f"{owner} は固定したモデルなので、学習しても変わりません。"
                f"この行を消して、{owner} をそのまま使ってください。"
            )
        else:
            message = ""
        if message:
            faults.append((name, message))
        elif leader.get("lora"):
            reading.models[name] = {"of": owner, "lora": False}
        else:
            reading.models[name] = {"frozen": True}
            reading.networks[name] = {"copies": owner}

    return faults


def language_message(
    reading: Reading, tree: ast.expr, data: Mapping[str, Any]
) -> str:
    """
    学習済みのモデルの呼び方と, 正解の渡し方の直す所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木
    data: Mapping[str, Any]
        データの名前

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    text = next((name for name in reading.sequences if name not in data),
                "qa")
    uses = text_uses(reading)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name, given = node.func.id, node.args
        first = getattr(given[0], "id", None) if given else None
        if name in reading.models and is_language(reading, name):
            example = f"{name}({text}, {text}_mask)"
            if first in data and data[first] != [1]:
                message = (
                    f"学習済みのモデル {name} は続きを書く言語モデルなので、渡せる"
                    f"のは文だけです。{first} は渡せません。画像の特徴を使うな"
                    f"ら「{IMAGE_EXAMPLE}」、音の特徴を使うなら「"
                    f"{SOUND_EXAMPLE}」のように、そのモデルの名前を書いてくだ"
                    "さい。"
                )
                return message
            if first in data and first in talk_columns(reading):
                row = uses[first][0][1]
                message = (
                    f"学習済みのモデル {name} に、列 {first} をそのまま渡していま"
                    f"す。会話を番号の並びにした {row} を使い、{name}({row}, "
                    f"{row}_mask) のように書いてください。"
                )
                return message
            if first in data:
                message = (
                    f"学習済みのモデル {name} に、列 {first} をそのまま渡していま"
                    "す。「式で使うもの」に「文」の行を書いて番号の並びにし、そ"
                    f"の名前を渡してください (例: {text}: 文 {first}、"
                    f"{example})。"
                )
                return message
            if len(given) not in (1, 2):
                message = (
                    f"学習済みのモデル {name} に渡すのは、文と、文のある位置の印の "
                    f"2 つです。{example} のように書いてください。"
                )
                return message
        if name in LABELED and len(given) == 2 and (
            getattr(given[1], "id", None) in reading.sequences
        ):
            wrong = given[1].id
            message = (
                f"{name} の 2 つ目は、{wrong} でなく {wrong}_labels にしてくださ"
                f"い。{wrong} はモデルが読む番号で、{wrong}_labels はその次に来"
                "る正解の番号です。"
            )
            return message

    # 列の中身は文なので, 「文」の行で番号にするまで計算に使えない
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    column = next((column for column in uses
                   if column in used and column in data), None)
    if column is None:
        return ""
    message = (
        f"{column} の中身は文なので、式で計算できません。番号の並びにした "
        f"{uses[column][0][1]} を使ってください。"
    )

    return message


def moving_models(reading: Reading, tree: ast.AST) -> list[str]:
    """
    式の値を小さくするときに変わる, 学習済みのモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.AST
        式の構文木

    Returns
    ----------
    names: list[str]
        固定していないモデルの名前 (式に出てくる順. 調整の前のモデルと, stop
        の中だけで呼ぶモデルは変わらないので除く)
    """
    found, seen, trees = [], set(), [tree]
    while trees:
        node = trees.pop(0)
        if isinstance(node, ast.Call) and node.func.id == "stop":
            continue
        if isinstance(node, ast.Name) and node.id not in seen:
            seen.add(node.id)
            network = reading.networks.get(node.id, {})
            if "pretrained" in network and "reads" not in network and (
                not reading.models[node.id].get("frozen")
            ):
                found.append(node.id)
            elif node.id in reading.values:
                # 途中の量は, その式の中で呼ぶモデルをたどる
                trees.append(parse_formula(
                    str(reading.values[node.id]), reading.models, True
                ))
        trees.extend(ast.iter_child_nodes(node))

    return found


def moving_note(reading: Reading, tree: ast.expr) -> str:
    """
    2 つの学習済みのモデルを比べる式で, 両方が学習で変わることを伝える文を返す関
    数

    手本まで変わると, 両方が同じ意味の無い文を書くようになっても, 違いは小さ
    くなり, 確認に使う値も良く見える

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        小さくするものの式の構文木

    Returns
    ----------
    message: str
        画面の文 (学習で変わる学習済みのモデルが 1 つ以下なら空)
    """
    moving = moving_models(reading, tree)
    if len(moving) < 2:
        return ""

    # kl の 1 つ目は手本
    model = next((
        first[0] for node in ast.walk(tree)
        if isinstance(node, ast.Call) and node.func.id == "kl" and node.args
        and len(first := moving_models(reading, node.args[0])) == 1
    ), moving[0])
    place = reading.networks[model]["pretrained"]
    message = (
        f"{' と '.join(moving)} の両方が、この式で学習します。手本にするモデル"
        "まで変わると、どちらも正しい文を書けなくなったときにも、この式の値は"
        f"良くなります。{model} を手本にするなら、「式で使うもの」の行を"
        f"「{model}: 学習済みのモデル {place}, 固定」にしてください。"
    )

    return message


def labels_fixed(reading: Reading, tree: ast.expr) -> str:
    """
    正解の渡し間違いを直した式を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木 (直した構文木に変わる)

    Returns
    ----------
    fixed: str
        正解の番号を渡すように直した式
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.func.id in LABELED and (
            len(node.args) == 2
            and getattr(node.args[1], "id", None) in reading.sequences
        ):
            node.args[1].id += "_labels"
    fixed = ast.unparse(tree)

    return fixed
